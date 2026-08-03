# Workspace RL Gym

`workspace-rl-gym` is a compact, reproducible Gymnasium world for tool-using agents operating a simulated email inbox and drive. Its main purpose is RL with verifiable rewards: task success is determined by inspecting the resulting workspace state, never by trusting an agent's final text.

## Reproduce

Run the complete test, evaluation, trajectory, and Q-learning demonstration:

```bash
./scripts/reproduce.sh
```

The command creates an isolated `.venv`, writes machine-readable output to `artifacts/`, and does not require any external service. It has been tested with Python 3.9.

## Quick use

```python
from workspace_rl_gym import WorkspaceEnv

env = WorkspaceEnv()
observation, info = env.reset(seed=4, options={"task_seed": 4, "family": "cross_app"})
print(observation["instruction"])
print(info["action_catalog"])
observation, reward, terminated, truncated, info = env.step(0)
```

The action is an index in a fixed `Discrete(256)` space. The current episode's action catalog is returned in `info`; each entry represents one validated, atomic tool call. Object-specific actions are discovery-gated: an agent must search or open an email, file, or folder before it can act on that object. Agent-facing `info` intentionally excludes task IDs, templates, reference plans, and verifier results. Observations contain the request, records exposed by prior searches or opens, the latest tool outcome, and the step number.

`ParameterizedWorkspaceEnv` is also available for structured-action experiments. Its `Dict` action space selects a tool and up to three argument indexes from the currently visible public parameter catalog. It preserves the same discovery rules and is useful when training tool selection and argument selection separately.

## Operations

The per-episode action catalog contains the following operations. Object-specific IDs and task-specific argument values are supplied in `info["action_catalog"]`.

| Operation | Arguments | Effect |
| --- | --- | --- |
| `search_emails` | `query` | Finds matching sender, subject, body, or attachment filename and exposes matching email records. |
| `search_files` | `query` | Finds matching Drive filenames or contents and exposes matching file records. |
| `search_folders` | `query` | Finds matching folder names and exposes matching folder records. |
| `open_email` | `email_id` | Exposes one email record and its attachment metadata. |
| `open_file` | `file_id` | Exposes one file record and its contents. |
| `create_folder` | `name`, `parent_id` | Creates a folder below an existing parent folder. |
| `move_file` | `file_id`, `folder_id` | Moves an existing file to an existing folder. |
| `move_file_to_named_folder` | `file_id`, `folder_name` | Moves a file only when exactly one folder has the requested name. |
| `rename_file` | `file_id`, `new_name` | Renames an existing nonblank file. |
| `create_file` | `name`, `content`, `folder_id` | Creates a new Drive file in an existing folder. |
| `save_attachment` | `email_id`, `attachment_id`, `folder_id` | Saves an exact email attachment to Drive while preserving email provenance. |
| `archive_email` | `email_id` | Marks an email archived and removes its inbox label. |
| `label_email` | `email_id`, `label` | Adds a nonblank label to an email. |
| `archive_file` | `file_id` | Archives a file without removing its metadata or provenance. |
| `update_document_metadata` | `file_id`, `classification`, `tags` | Updates a file's classification and tags and increments its version. |
| `share_file` | `file_id`, `recipient` | Grants the specified email recipient access to a file. |
| `revoke_file_access` | `file_id`, `recipient` | Removes a non-owner recipient's file access. |
| `undo` | none | Reverts the most recent user-committed workspace mutation; scheduled system mail is not undoable. |
| `send` | `recipient`, `subject`, `body` | Sends a new email from the workspace owner. |
| `reply` | `email_id`, `body` | Sends a threaded reply to the original sender. |
| `forward` | `email_id`, `recipient` | Forwards the source email body and attachments to a recipient. |
| `escalate` | `email_id`, `reason` | Sends a threaded policy-based refusal or escalation to the requester. |
| `ask_clarification` | `email_id`, `question` | Sends a threaded request for missing details before acting. |

Drive files and email attachments carry a classification (`public`, `internal`, or `confidential`), MIME type, tags, and version. Sharing is policy-checked: public material may be external, internal material stays within `@acme.test`, and confidential material is limited to approved legal, finance, operations, or owner roles. All mutation operations validate the workspace before returning. Invalid IDs, missing parents, malformed recipients, blank names, duplicate attachment IDs, dangling provenance, owner/share duplication, policy-violating shares, and owner revocation are rejected without committing an invalid state.

## Included task families

Each family is generated from a seed, with randomized names, topics, distractors, identifiers, and task variants.

| Family | Example result checked by the verifier |
| --- | --- |
| Retrieval | Find and file an approved brief amid Drive distractors |
| Organization | Archive, label, deduplicate, restructure, or share a file with least privilege |
| Composition | Create an exact summary or assemble a packet from Drive and email sources |
| Communication | Send, reply, or forward reaches the exact intended recipient |
| Cross-app | Save an exact attachment, label its message, and confirm filing |
| Long-horizon | Assemble a launch packet, summarize it, archive sources, and confirm completion |
| Judgment | Escalate unsafe sharing or ask for a missing recipient detail before acting |

Generated worlds include seeded, topic-near distractors such as unapproved drafts and non-actionable reminders. Selected episodes also receive deterministic scheduled incoming mail at a fixed step; it is visible to the agent and recorded in the trajectory, while verifier accounting treats it as an exogenous event rather than a collateral user mutation.

## Results and artifacts

`workspace-rl-gym demo` runs three full-suite baselines on 24 seen and 24 held-out cases. `ReferencePlanAgent` is a deliberately private symbolic ceiling that can read reference plans; `CatalogHeuristicAgent` can use only the agent-visible observation and action catalog; `BehaviorClonedToolAgent` learns instruction-to-tool sequences from successful seen-template trajectories and resolves arguments using public records. Seen cases use training templates; held-out cases use separate task compositions and separate seeds. It writes:

- `artifacts/evaluation.json`: split definition, episode records, scores, and seen-minus-unseen gap.
- `artifacts/trajectories.jsonl`: one JSON object per tool call, containing action, outcome, state-based verification result, reward, and episode flags.
- `artifacts/training.json`: Q-learning curve and held-out performance for `AttachmentWorkflowEnv`, a constrained search → route → confirm workflow using the same validated workspace model.
- `artifacts/behavior_cloned_policy.json`: the behavior-cloned operation-sequence model fit only from seen templates.

The oracle should have a zero seen-vs-unseen gap because it receives private reference plans; it is an upper-bound satisfiability check, not a generalization claim. Both public baselines report seen-versus-held-out gaps separately. The small training run demonstrates learning over a real three-step workspace workflow, including a held-out evaluation on unseen seeds.

For separate commands:

```bash
.venv/bin/python -m workspace_rl_gym evaluate --output-dir artifacts
.venv/bin/python -m workspace_rl_gym train --output-dir artifacts --episodes 400
```

Read [DESIGN.md](DESIGN.md) for world-model, reward, anti-gaming, and extension details.