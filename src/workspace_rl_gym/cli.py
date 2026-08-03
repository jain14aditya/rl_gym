"""Command-line entry point for reproducible demonstrations and results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from workspace_rl_gym.agents import CatalogHeuristicAgent, ReferencePlanAgent, run_episode, train_behavior_cloned_agent
from workspace_rl_gym.env import WorkspaceEnv
from workspace_rl_gym.tasks import split_cases
from workspace_rl_gym.training import train_q_learning


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate(output_dir: Path, episodes_per_split: int) -> Dict:
    """Evaluate private-oracle and public-catalog baselines on disjoint cases."""
    seen, unseen = split_cases(episodes_per_split)
    records: List[Dict] = []
    trajectory_path = output_dir / "trajectories.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    with trajectory_path.open("w", encoding="utf-8") as stream:
        cloned_agent = train_behavior_cloned_agent(seen)
        for agent_name, agent in (
            ("reference_oracle", ReferencePlanAgent()),
            ("catalog_heuristic", CatalogHeuristicAgent()),
            ("behavior_cloned", cloned_agent),
        ):
            for split_name, cases in (("seen", seen), ("unseen", unseen)):
                for seed, template in cases:
                    episode = run_episode(WorkspaceEnv(), agent, seed, template)
                    records.append({"agent": agent_name, "split": split_name, "seed": seed, **{key: value for key, value in episode.items() if key != "trajectory"}})
                    for event in episode["trajectory"]:
                        stream.write(json.dumps({"agent": agent_name, "split": split_name, "seed": seed, "task_id": episode["task_id"], "family": episode["family"], "template": episode["template"], **event}, sort_keys=True) + "\n")
    aggregates = defaultdict(list)
    for record in records:
        aggregates[record["agent"], record["split"]].append(record)
    summary = {
        agent: {
            split: {
            "episodes": len(items),
            "success_rate": sum(item["success"] for item in items) / len(items),
            "mean_reward": sum(item["total_reward"] for item in items) / len(items),
            "mean_steps": sum(item["steps"] for item in items) / len(items),
            }
            for (recorded_agent, split), items in aggregates.items() if recorded_agent == agent
        }
        for agent in sorted({record["agent"] for record in records})
    }
    report = {
        "agents": {
            "reference_oracle": "private symbolic ceiling",
            "catalog_heuristic": "public observation and action-catalog baseline",
            "behavior_cloned": "public behavior-cloned tool policy fit only on seen trajectory templates",
        },
        "split_definition": "seen cases use TRAIN_TEMPLATES with seeds [0,n); held-out cases use disjoint HELD_OUT_TEMPLATES with seeds [10000,10000+n)",
        "summary": summary,
        "seen_minus_unseen_success_rate": {agent: values["seen"]["success_rate"] - values["unseen"]["success_rate"] for agent, values in summary.items()},
        "episodes": records,
        "trajectory_log": str(trajectory_path),
    }
    _write_json(output_dir / "evaluation.json", report)
    _write_json(output_dir / "behavior_cloned_policy.json", {"trained_on": "seen TRAIN_TEMPLATES only", "plans": cloned_agent.model()})
    return report


def train(output_dir: Path, episodes: int, seed: int) -> Dict:
    result = train_q_learning(episodes=episodes, seed=seed)
    report = {
        "environment": "AttachmentWorkflowEnv",
        "episodes": episodes,
        "seed": seed,
        "evaluation_success_rate": result.evaluation_success,
        "learning_curve": result.curve,
        "q_table": result.q_table,
    }
    _write_json(output_dir / "training.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Workspace RL Gym")
    parser.add_argument("command", choices=("demo", "evaluate", "train"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--episodes", type=int, default=400, help="Q-learning episodes for the train command")
    parser.add_argument("--eval-episodes", type=int, default=24, help="Episodes in each seen/held-out evaluation split")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.command in {"demo", "evaluate"}:
        result = evaluate(args.output_dir, args.eval_episodes)
        print(json.dumps(result["summary"], indent=2, sort_keys=True))
    if args.command in {"demo", "train"}:
        result = train(args.output_dir, args.episodes, args.seed)
        print(json.dumps({"training_evaluation_success_rate": result["evaluation_success_rate"]}, indent=2))
