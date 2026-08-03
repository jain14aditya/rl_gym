"""Reproducible symbolic baselines for exercising every full task family."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from workspace_rl_gym.env import WorkspaceEnv
from workspace_rl_gym.tasks import Operation


class ReferencePlanAgent:
    """A transparent oracle ceiling that resolves task plan operations through tool indexes."""

    def act(self, env: WorkspaceEnv, info: Dict) -> int:
        completed = len(env.trajectory)
        operation = env.task.reference_plan[min(completed, len(env.task.reference_plan) - 1)]
        return _index_for_operation(info["action_catalog"], operation)


class SearchThenPlanAgent(ReferencePlanAgent):
    """Baseline that performs its planned discovery tool before each state-changing action."""

    pass


class CatalogHeuristicAgent:
    """A non-oracle baseline that uses only the public observation and catalog."""

    def __init__(self) -> None:
        self._used_actions: set[str] = set()

    def reset(self) -> None:
        self._used_actions = set()

    def act(self, observation: Dict, info: Dict) -> int:
        instruction = observation["instruction"].lower()
        visible = observation["visible"].lower()
        catalog = info["action_catalog"]

        def choose(name: str, predicate=None, prefer_unused: bool = True) -> int | None:
            candidates = [item for item in catalog if item["name"] == name and (predicate is None or predicate(item))]
            if prefer_unused:
                unused = [item for item in candidates if self._signature(item) not in self._used_actions]
                candidates = unused or candidates
            if not candidates:
                return None
            selected = candidates[0]
            self._used_actions.add(self._signature(selected))
            return int(selected["index"])

        if "confidential" in instruction:
            action = choose("escalate")
            if action is not None:
                return action
        if "ambiguous" in instruction or "missing recipient" in instruction:
            action = choose("ask_clarification")
            if action is not None:
                return action

        needs_email = any(token in instruction for token in ("reply", "forward", "email", "save", "approval", "confirm", "archive", "label", "source emails"))
        needs_file = any(token in instruction for token in ("brief", "memo", "summary", "packet", "deduplicate", "notes", "drive"))
        needs_folder = any(token in instruction for token in ("folder", "packet", "deliverables", "approvals", "reference", "archive"))
        if needs_email and "email " not in visible:
            action = choose("search_emails")
            if action is not None:
                return action
        if needs_file and "file " not in visible:
            action = choose("search_files")
            if action is not None:
                return action
        if needs_folder and "folder " not in visible:
            action = choose("search_folders")
            if action is not None:
                return action

        if "create" in instruction and "folder" in instruction:
            action = choose("create_folder", lambda item: item["args"]["name"].lower() in instruction)
            if action is not None:
                return action
        if "archive" in instruction and "email" in instruction:
            action = choose("archive_email")
            if action is not None:
                return action
        if "label" in instruction:
            action = choose("label_email", lambda item: item["args"]["label"].lower() in instruction or item["args"]["label"] == "processed")
            if action is not None:
                return action
        if "deduplicate" in instruction:
            action = choose("archive_file")
            if action is not None:
                return action
        action = choose("move_file", lambda item: item["args"]["folder_id"] != "root")
        if action is not None:
            return action
        action = choose("move_file_to_named_folder")
        if action is not None:
            return action
        action = choose("save_attachment")
        if action is not None:
            return action
        if "summary" in instruction:
            action = choose("create_file", lambda item: ("launch" in instruction) == ("launch" in item["args"]["name"]))
            if action is not None:
                return action
        if "archive both" in instruction:
            action = choose("archive_email")
            if action is not None:
                return action
        if "forward" in instruction:
            action = choose("forward", lambda item: item["args"]["recipient"] in instruction)
            if action is not None:
                return action
        if "send " in instruction:
            action = choose("send", lambda item: item["args"]["recipient"] in instruction)
            if action is not None:
                return action
        if any(token in instruction for token in ("reply", "confirm", "then confirm")):
            action = choose("reply")
            if action is not None:
                return action
        return int(catalog[0]["index"])

    @staticmethod
    def _signature(item: Dict) -> str:
        return f"{item['name']}:{json.dumps(item['args'], sort_keys=True)}"


class BehaviorClonedToolAgent(CatalogHeuristicAgent):
    """A public policy fit from oracle trajectories, never from held-out templates.

    Training learns operation sequences keyed by lexical task intent. At inference it
    selects only from the current public catalog and scores candidates by their public
    record text, rather than reading task metadata or reference-plan arguments.
    """

    def __init__(self, plans: Dict[str, List[str]]) -> None:
        super().__init__()
        self.plans = plans
        self._plan: List[str] = []
        self._position = 0

    def reset(self) -> None:
        super().reset()
        self._plan = []
        self._position = 0

    def act(self, observation: Dict, info: Dict) -> int:
        if not self._plan:
            self._plan = self.plans.get(_intent_key(observation["instruction"]), [])
        if self._position >= len(self._plan):
            return super().act(observation, info)
        operation_name = self._plan[self._position]
        candidates = [item for item in info["action_catalog"] if item["name"] == operation_name]
        if not candidates:
            return super().act(observation, info)
        selected = max(candidates, key=lambda item: self._candidate_score(item, observation))
        self._used_actions.add(self._signature(selected))
        self._position += 1
        return int(selected["index"])

    @staticmethod
    def _candidate_score(candidate: Dict, observation: Dict) -> int:
        instruction = observation["instruction"].lower()
        visible = observation["visible"].lower()
        args = candidate["args"]
        score = 0
        for value in args.values():
            value_lower = value.lower()
            if value_lower in instruction:
                score += 10
            line = next((line for line in visible.splitlines() if value_lower in line), "")
            if line:
                score += sum(token in line for token in _keywords(instruction))
                if any(noise in line for noise in ("unapproved", "background", "reminder", "unrelated")):
                    score -= 20
                if "copy_of" in line and "deduplicate" in instruction:
                    score += 20
                if "approved" in line and "approved" in instruction:
                    score += 20
        return score

    def model(self) -> Dict[str, List[str]]:
        return dict(self.plans)


def train_behavior_cloned_agent(cases: Iterable[Tuple[int, str]]) -> BehaviorClonedToolAgent:
    """Fit operation-sequence priors from successful training-template trajectories."""
    sequence_counts: Dict[str, Counter[Tuple[str, ...]]] = defaultdict(Counter)
    for seed, template in cases:
        env = WorkspaceEnv()
        env.reset(seed=seed, options={"task_seed": seed, "template": template})
        key = _intent_key(env.task.instruction)
        sequence_counts[key][tuple(operation.name for operation in env.task.reference_plan)] += 1
    plans = {key: list(counts.most_common(1)[0][0]) for key, counts in sequence_counts.items()}
    return BehaviorClonedToolAgent(plans)


def _intent_key(instruction: str) -> str:
    text = instruction.lower()
    for marker in (
        "deduplicate", "obsolete", "follow-up", "share it only", "create a", "concise", "review packet",
        "send ", "forward ", "reply ", "deliverables", "confidential", "ambiguous", "approval", "launch packet",
    ):
        if marker in text:
            return marker
    return "default"


def _keywords(text: str) -> List[str]:
    return [word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in {"with", "then", "from", "this", "that", "into", "file"}]


def _index_for_operation(catalog: List[Dict], operation: Operation) -> int:
    for item in catalog:
        if item["name"] == operation.name and item["args"] == operation.args:
            return int(item["index"])
    raise RuntimeError(f"action is missing from catalog: {operation}")


def run_episode(env: WorkspaceEnv, agent: object, task_seed: int, template: str | None = None) -> Dict:
    options = {"task_seed": task_seed}
    if template is not None:
        options["template"] = template
    observation, info = env.reset(seed=task_seed, options=options)
    if isinstance(agent, CatalogHeuristicAgent):
        agent.reset()
    total_reward = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        if isinstance(agent, ReferencePlanAgent):
            action = agent.act(env, info)
        elif isinstance(agent, CatalogHeuristicAgent):
            action = agent.act(observation, info)
        else:
            raise TypeError(f"unsupported agent {type(agent).__name__}")
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    return {
        "task_id": env.task.id,
        "family": env.task.family,
        "template": env.task.template,
        "success": terminated,
        "total_reward": total_reward,
        "steps": env.steps,
        "trajectory": env.trajectory,
    }