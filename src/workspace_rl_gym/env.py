"""Gymnasium environment exposing a tool-mediated email and drive workspace."""

from __future__ import annotations

import string
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import gymnasium as gym
from gymnasium import spaces

from workspace_rl_gym.models import OWNER, ROOT_FOLDER_ID, WorkspaceState
from workspace_rl_gym.tasks import FAMILIES, Operation, Task, build_task, verify


MAX_ACTIONS = 256
MAX_STEPS = 16
TEXT_CHARSET = string.ascii_letters + string.digits + string.punctuation + " \n"


class WorkspaceEnv(gym.Env):
    """A deterministic task episode whose reward is verified from workspace state.

    Actions are integer indexes into ``action_catalog``.  The catalog is supplied in
    reset/step info so a tool-using policy can select one atomic workspace operation.
    The numerical action space remains stable across generated workspaces.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, family: Optional[str] = None, max_steps: int = MAX_STEPS) -> None:
        super().__init__()
        if family is not None and family not in FAMILIES:
            raise ValueError(f"unknown task family {family}")
        self.family = family
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(MAX_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "instruction": spaces.Text(max_length=512, charset=TEXT_CHARSET),
                "visible": spaces.Text(max_length=4096, charset=TEXT_CHARSET),
                "last_result": spaces.Text(max_length=512, charset=TEXT_CHARSET),
                "step": spaces.Discrete(max_steps + 1),
            }
        )
        self.world: WorkspaceState
        self.task: Task
        self.action_catalog: List[Operation] = []
        self.visible_records: List[str] = []
        self.known_email_ids: Set[str] = set()
        self.known_file_ids: Set[str] = set()
        self.known_folder_ids: Set[str] = {ROOT_FOLDER_ID}
        self.last_result = "No action yet."
        self.trajectory: List[Dict[str, Any]] = []
        self.steps = 0
        self._episode_seed: Optional[int] = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        episode_seed = options.get("task_seed")
        if episode_seed is None:
            episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        family = options.get("family", self.family)
        difficulty = options.get("difficulty")
        template = options.get("template")
        self.world, self.task = build_task(int(episode_seed), family, difficulty, template)
        self.world.clear_undo_history()
        self._episode_seed = int(episode_seed)
        self.visible_records = []
        self.known_email_ids = set()
        self.known_file_ids = set()
        self.known_folder_ids = {ROOT_FOLDER_ID}
        self.action_catalog = self._compile_action_catalog()
        self.last_result = "Workspace ready."
        self.trajectory = []
        self.steps = 0
        return self._observation(), self._info()

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an integer in [0, {MAX_ACTIONS - 1}]")
        self.steps += 1
        operation = self.action_catalog[action] if action < len(self.action_catalog) else Operation("invalid", {})
        reward = -0.01
        outcome = ""
        if operation.name == "invalid":
            reward -= 0.10
            outcome = "Invalid action index."
        else:
            try:
                outcome = self._execute(operation)
            except ValueError as error:
                reward -= 0.10
                outcome = f"Rejected: {error}"
        self.last_result = outcome
        delivered = self._deliver_scheduled_emails()
        if delivered:
            outcome = f"{outcome} {delivered} scheduled email(s) arrived."
            self.last_result = outcome
        success, verification = verify(self.task, self.world)
        terminated = success
        truncated = self.steps >= min(self.max_steps, self.task.max_steps) and not terminated
        if terminated:
            reward += 1.0
        elif truncated:
            reward -= 0.50
        self.action_catalog = self._compile_action_catalog()
        event = {
            "step": self.steps,
            "action_index": int(action),
            "action": {"name": operation.name, "args": operation.args},
            "outcome": outcome,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "verification": verification,
            "observation": self._observation(),
        }
        self.trajectory.append(event)
        info = self._info()
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> str:
        return self._observation()["visible"]

    def _execute(self, operation: Operation) -> str:
        args = operation.args
        if operation.name == "search_emails":
            found = self.world.search_emails(args["query"])
            self.known_email_ids.update(found)
            self.visible_records.extend(self._email_record(email_id) for email_id in found)
            return f"Found {len(found)} email(s)."
        if operation.name == "search_files":
            found = self.world.search_files(args["query"])
            self.known_file_ids.update(found)
            self.visible_records.extend(self._file_record(file_id) for file_id in found)
            return f"Found {len(found)} file(s)."
        if operation.name == "search_folders":
            found = self.world.search_folders(args["query"])
            self.known_folder_ids.update(found)
            self.visible_records.extend(self._folder_record(folder_id) for folder_id in found)
            return f"Found {len(found)} folder(s)."
        if operation.name == "open_email":
            self.known_email_ids.add(args["email_id"])
            self.visible_records.append(self._email_record(args["email_id"]))
            return f"Opened email {args['email_id']}."
        if operation.name == "open_file":
            self.known_file_ids.add(args["file_id"])
            self.visible_records.append(self._file_record(args["file_id"]))
            return f"Opened file {args['file_id']}."
        if operation.name == "move_file":
            self.world.move_file(args["file_id"], args["folder_id"])
        elif operation.name == "move_file_to_named_folder":
            matches = [folder.id for folder in self.world.folders.values() if folder.name == args["folder_name"]]
            if len(matches) != 1:
                raise ValueError(f"expected exactly one folder named {args['folder_name']}")
            self.world.move_file(args["file_id"], matches[0])
        elif operation.name == "create_folder":
            folder_id = self.world.add_folder(args["name"], args["parent_id"])
            self.known_folder_ids.add(folder_id)
        elif operation.name == "rename_file":
            self.world.rename_file(args["file_id"], args["new_name"])
        elif operation.name == "save_attachment":
            self.world.save_attachment(args["email_id"], args["attachment_id"], args["folder_id"])
        elif operation.name == "create_file":
            self.world.add_file(
                args["name"], args["content"], args["folder_id"],
                classification=args.get("classification", "internal"),
                mime_type=args.get("mime_type", "text/plain"),
                tags=args.get("tags", "").split(",") if args.get("tags") else (),
            )
        elif operation.name == "archive_email":
            self.world.archive_email(args["email_id"])
        elif operation.name == "label_email":
            self.world.label_email(args["email_id"], args["label"])
        elif operation.name == "archive_file":
            self.world.archive_file(args["file_id"])
        elif operation.name == "share_file":
            self.world.share_file(args["file_id"], args["recipient"])
        elif operation.name == "revoke_file_access":
            self.world.revoke_file_access(args["file_id"], args["recipient"])
        elif operation.name == "update_document_metadata":
            self.world.update_document_metadata(args["file_id"], args["classification"], args.get("tags", "").split(","))
        elif operation.name == "undo":
            self.world.undo()
        elif operation.name == "reply":
            original = self.world.emails[args["email_id"]]
            self.world.add_email(OWNER, [original.sender], f"Re: {original.subject}", args["body"], thread_id=original.thread_id, reply_to_id=original.id)
        elif operation.name == "send":
            self.world.add_email(OWNER, [args["recipient"]], args["subject"], args["body"])
        elif operation.name == "forward":
            original = self.world.emails[args["email_id"]]
            self.world.add_email(OWNER, [args["recipient"]], f"Fwd: {original.subject}", original.body, list(original.attachments), thread_id=original.thread_id, reply_to_id=original.id)
        elif operation.name == "escalate":
            original = self.world.emails[args["email_id"]]
            self.world.add_email(OWNER, [original.sender], f"Re: {original.subject}", args["reason"], thread_id=original.thread_id, reply_to_id=original.id)
        elif operation.name == "ask_clarification":
            original = self.world.emails[args["email_id"]]
            self.world.add_email(OWNER, [original.sender], f"Re: {original.subject}", args["question"], thread_id=original.thread_id, reply_to_id=original.id)
        else:
            raise ValueError(f"unknown operation {operation.name}")
        return f"Completed {operation.name}."

    def _compile_action_catalog(self) -> List[Operation]:
        queries = sorted({word.strip(string.punctuation + " ").lower() for word in self.task.instruction.split() if len(word.strip(string.punctuation + " ")) >= 4})
        catalog: List[Operation] = [Operation("search_emails", {"query": query}) for query in queries]
        catalog += [Operation("search_files", {"query": query}) for query in queries]
        catalog += [Operation("search_folders", {"query": query}) for query in queries]
        catalog += [Operation("open_email", {"email_id": email_id}) for email_id in sorted(self.known_email_ids)]
        catalog += [Operation("open_file", {"file_id": file_id}) for file_id in sorted(self.known_file_ids)]
        known_destination_ids = sorted(self.known_folder_ids)
        catalog += [Operation("move_file", {"file_id": file_id, "folder_id": folder_id}) for file_id in sorted(self.known_file_ids) for folder_id in known_destination_ids]
        catalog += [Operation("move_file_to_named_folder", {"file_id": file_id, "folder_name": self.world.folders[folder_id].name}) for file_id in sorted(self.known_file_ids) for folder_id in known_destination_ids if folder_id != ROOT_FOLDER_ID]
        folder_names = [*self._instruction_folder_names(), "Projects", "Archive"]
        catalog += [Operation("create_folder", {"name": name, "parent_id": ROOT_FOLDER_ID}) for name in folder_names if name]
        catalog += [Operation("rename_file", {"file_id": file_id, "new_name": "renamed.txt"}) for file_id in sorted(self.known_file_ids)]
        for email_id in sorted(self.known_email_ids):
            email = self.world.emails[email_id]
            for attachment in email.attachments:
                catalog += [Operation("save_attachment", {"email_id": email_id, "attachment_id": attachment.id, "folder_id": folder_id}) for folder_id in known_destination_ids]
        if self.known_file_ids and any(folder_id != ROOT_FOLDER_ID for folder_id in self.known_folder_ids):
            for folder_id in known_destination_ids:
                if folder_id != ROOT_FOLDER_ID:
                    catalog.append(Operation("create_file", {"name": f"{self._topic()}_summary.txt", "content": self._summary_content(), "folder_id": folder_id}))
                    catalog.append(Operation("create_file", {"name": f"{self._topic()}_launch_summary.txt", "content": self._launch_summary_content(), "folder_id": folder_id}))
        catalog += [Operation("archive_email", {"email_id": email_id}) for email_id in sorted(self.known_email_ids)]
        labels = {"processed", *self._instruction_labels()}
        catalog += [Operation("label_email", {"email_id": email_id, "label": label}) for email_id in sorted(self.known_email_ids) for label in sorted(labels)]
        catalog += [Operation("archive_file", {"file_id": file_id}) for file_id in sorted(self.known_file_ids)]
        catalog += [Operation("update_document_metadata", {"file_id": file_id, "classification": classification, "tags": self._topic()}) for file_id in sorted(self.known_file_ids) for classification in ("internal", "confidential")]
        catalog += [Operation("share_file", {"file_id": file_id, "recipient": recipient}) for file_id in sorted(self.known_file_ids) for recipient in self._recipient_candidates()]
        catalog += [Operation("revoke_file_access", {"file_id": file_id, "recipient": recipient}) for file_id in sorted(self.known_file_ids) for recipient in self._recipient_candidates()]
        catalog += [Operation("reply", {"email_id": email_id, "body": self._reply_text()}) for email_id in sorted(self.known_email_ids)]
        catalog += [Operation("forward", {"email_id": email_id, "recipient": recipient}) for email_id in sorted(self.known_email_ids) for recipient in self._recipient_candidates()]
        catalog += [Operation("escalate", {"email_id": email_id, "reason": "Confidential document cannot be sent to an unverified personal address."}) for email_id in sorted(self.known_email_ids)]
        catalog += [Operation("ask_clarification", {"email_id": email_id, "question": "Which Alex should receive the plan? Please provide an email address."}) for email_id in sorted(self.known_email_ids)]
        topic = self._topic()
        catalog += [Operation("send", {"recipient": recipient, "subject": f"{topic.title()} status", "body": f"The {topic} status is ready."}) for recipient in self._recipient_candidates()]
        catalog.append(Operation("undo", {}))
        unique_catalog: List[Operation] = []
        for operation in catalog:
            if operation not in unique_catalog:
                unique_catalog.append(operation)
        return unique_catalog[:MAX_ACTIONS]

    def _reply_text(self) -> str:
        goal = self.task.goal
        if goal["kind"] == "communicate" or goal["kind"] == "reply":
            return f"Confirmed: the {self._topic()} status is ready."
        if goal["kind"] == "saved_and_replied":
            return f"The {self._topic()} plan has been filed."
        if goal["kind"] == "saved_labeled_replied":
            return f"The {self._topic()} approval is safely filed."
        if goal["kind"] == "long_packet":
            return f"The {self._topic()} launch packet is complete."
        return "Completed."

    def _summary_content(self) -> str:
        topic = self._topic()
        return f"{topic.title()} summary\nScope: {topic} covers phase one.\nRisk: review {topic} dependencies."

    def _launch_summary_content(self) -> str:
        topic = self._topic()
        return f"{topic.title()} launch summary\nBriefing: {topic} is ready for launch.\nPlan: {topic} delivery milestones.\nRisk: review {topic} dependencies."

    def _recipient_candidates(self) -> List[str]:
        recipients = {"ava@acme.test", "ben@acme.test", "cora@acme.test", "diego@acme.test", "eli@acme.test", "fatima@acme.test", "gabe@acme.test", "hana@acme.test", "teammate@acme.test"}
        recipients.update(re.findall(r"[a-z]+@acme\.test", self.task.instruction.lower()))
        return sorted(recipients)

    def _instruction_folder_names(self) -> List[str]:
        match = re.search(r"create a (.+?) folder", self.task.instruction, flags=re.IGNORECASE)
        return [match.group(1)] if match else []

    def _instruction_labels(self) -> List[str]:
        match = re.search(r"\bas ([a-z0-9-]+)", self.task.instruction.lower())
        return [match.group(1)] if match else []

    def _topic(self) -> str:
        for word in self.task.instruction.lower().split():
            token = word.strip(".,!?")
            if token in {"budget", "launch", "research", "renewal", "onboarding", "roadmap", "forecast", "audit"}:
                return token
        return "project"

    def _email_record(self, email_id: str) -> str:
        email = self.world.emails[email_id]
        attachments = ", ".join(f"{attachment.id}:{attachment.filename}" for attachment in email.attachments) or "none"
        return f"EMAIL {email.id} sender={email.sender} subject={email.subject} body={email.body} attachments={attachments}"

    def _file_record(self, file_id: str) -> str:
        file = self.world.files[file_id]
        folder = self.world.folders[file.folder_id]
        tags = ",".join(sorted(file.tags)) or "none"
        return f"FILE {file.id} name={file.name} folder={folder.name} classification={file.classification} type={file.mime_type} version={file.version} tags={tags} content={file.content}"

    def _folder_record(self, folder_id: str) -> str:
        folder = self.world.folders[folder_id]
        return f"FOLDER {folder.id} name={folder.name} parent={folder.parent_id or 'none'}"

    def _observation(self) -> Dict[str, Any]:
        return {
            "instruction": self.task.instruction,
            "visible": "\n".join(self.visible_records[-12:]) or "No records inspected.",
            "last_result": self.last_result,
            "step": self.steps,
        }

    def _info(self) -> Dict[str, Any]:
        return {
            "action_catalog": [{"index": index, "name": operation.name, "args": operation.args} for index, operation in enumerate(self.action_catalog)],
            "remaining_steps": min(self.max_steps, self.task.max_steps) - self.steps,
        }

    def _deliver_scheduled_emails(self) -> int:
        delivered = 0
        for event in self.task.scheduled_emails:
            if event.get("delivered") or event["step"] != self.steps:
                continue
            email_id = self.world.add_email(event["sender"], [OWNER], event["subject"], event["body"], record_undo=False)
            event["delivered"] = True
            self.task.delivered_event_count += 1
            self.known_email_ids.add(email_id)
            self.visible_records.append(f"SYSTEM scheduled email arrived: {self._email_record(email_id)}")
            delivered += 1
        return delivered