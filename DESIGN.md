# Workspace RL Gym: Design Notes

## Purpose and boundary

The environment is a deterministic, in-memory simulation of email and drive work. An episode begins with an instruction and a procedurally generated workspace. The agent selects one operation at a time from an action catalog, and Gymnasium returns an observation, numeric reward, termination flag, truncation flag, and metadata.

The benchmark is intentionally not an imitation of a provider API. The goal is a small environment whose semantics can be inspected, tested, seeded, and attacked. It implements the operational core: email threads/attachments/labels/archive, folders/files/content, and file sharing. A single `WorkspaceState` owns both apps and is the only layer permitted to mutate them.

## Observation and action interface

The observation is a Gymnasium `Dict` of bounded `Text` fields plus a bounded step integer:

- `instruction`: the user request.
- `visible`: email/file records revealed only by search or open tool calls in this episode.
- `last_result`: result of the immediately preceding operation.
- `step`: current step number.

The action space is always `Discrete(256)`. At reset, the environment exposes discovery actions for email, files, and folders. Object-specific open, move, save, reply, label, archive, share, and revoke actions appear only after a search or open has exposed their IDs; folder destinations are similarly discovery-gated. The catalog is supplied in `info`, so a policy can emit an integer while a tool agent can see exactly what call it invokes. Keeping the numerical space fixed permits ordinary Gym algorithms; keeping object actions gated prevents invented IDs and removes pre-discovery plan leakage.

Agent-facing `info` contains only the current action catalog and remaining budget. Task IDs, seed, family, template, reference plan, and verifier result are retained privately for logging and evaluation, rather than being exposed to the acting policy.

For argument-learning experiments, `ParameterizedWorkspaceEnv` adapts the same public catalog into a Gymnasium `Dict` action with a tool index and three argument indexes. Its parameter vocabulary is built from the currently visible public candidates, so structured policies cannot select hidden object IDs.

## State integrity

Every mutation calls `WorkspaceState.validate()`. The checker enforces a root folder, live parents and acyclic folder structure, a valid folder and owner for every file, live email provenance for saved attachments, nonblank file/email fields, existing reply targets, and unique attachment IDs inside each email. Invalid object references throw `ValueError`; `step` catches this as a rejected tool operation and leaves state unchanged. Thus arbitrary action sequences cannot create dangling folders, dangling provenance, malformed messages, or impossible cross-app references.

At task creation, the generator snapshots every folder, file, and email not explicitly allowed to change. Verification additionally checks exact folder/file/email count deltas. A task cannot succeed by completing the target while moving, archiving, sharing, relabeling, or duplicating unrelated workspace objects. The model also rejects malformed share recipients, an attempt to share with an existing owner, and revocation of owner access. This protected-state check is independent of the Gym termination logic and is included in every trajectory event.

Files and attachments also have a classification, MIME type, tags, and version. Public content can be shared externally; internal content requires an `@acme.test` recipient; confidential material is limited to owner, legal, finance, and operations roles from a deterministic role directory. A metadata mutation increments document version. User mutations create deep-copy transaction checkpoints, and `undo` restores the immediately preceding user state; exogenous scheduled mail deliberately bypasses that journal.

## Scenarios and generation

Task seeds choose people, subjects, document topics, background noise, object IDs, and difficulty budgets. Named templates cover retrieval; archive, label, deduplication, folder restructuring, and least-privilege sharing; summary and cross-app packet composition; send/reply/forward; attachment filing and confirmation; a nine-operation launch-packet workflow; unsafe-request escalation; and recipient clarification. Each world also includes seeded near-match distractors, including unapproved topic drafts and non-actionable topic reminders. Selected non-judgment episodes receive a deterministic scheduled incoming email after step two. The seed fully controls the initial state, distractors, scheduled events, and task. `reset(seed=..., options={"task_seed": ..., "template": ...})` reproduces a particular template exactly.

Evaluation uses disjoint template and seed domains. Seen cases cycle through `TRAIN_TEMPLATES` with seeds `[0, n)`; held-out cases cycle through `HELD_OUT_TEMPLATES` with seeds `[10000, 10000+n)`. The held-out suite therefore reserves full compositions, including restructuring, cross-app label-and-confirm, long-horizon packet assembly, and clarification, instead of only changing names or object IDs. The JSON report names every template and includes the success-rate difference.

## Reward and anti-gaming

The reward is mostly terminal by design:

$$r_t = -0.01 - 0.10\mathbf{1}_{\mathrm{invalid}} + 1.0\mathbf{1}_{\mathrm{verified\ success}} - 0.5\mathbf{1}_{\mathrm{timeout}}.$$

There is no reward for searching, opening, self-reporting, making a document with a plausible name, or sending a semantically similar reply. This closes common reward-hacking routes such as repeated lookups, declaring a task done, saving the wrong attachment, copying content to the wrong folder, replying to a different email, or placing the right filename over incorrect content. The cross-app predicate checks source-email provenance, attachment filename, attachment bytes-as-text, destination, label, and confirmation reply. Other predicates similarly inspect exact IDs, relationship structure, exact recipient sets, content, archival state, and protected-state snapshots.

The reward still has limitations. The summary verifier uses an exact deterministic generated document instead of full semantic entailment; a stronger implementation would use structured source citations and a deterministic document schema. The role directory is a compact deterministic policy model rather than a full ACL graph with delegation and expiry. The environment also gives the agent a finite visible parameter vocabulary; production API agents must contend with open-ended argument synthesis and larger object spaces. These are explicit extension points, not claims that the simplified model captures every workspace hazard.

## Baseline and learning demonstration

`ReferencePlanAgent` is a private symbolic reference-policy ceiling. It executes task-generated plans across all task families, records every event, and measures verifier satisfiability. It is intentionally excluded from claims about learned or public-policy generalization. `CatalogHeuristicAgent` is the non-oracle full-suite baseline: it chooses from only the observation and discovery-gated catalog. `BehaviorClonedToolAgent` is trained only from successful trajectories of `TRAIN_TEMPLATES`; it learns lexical intent-to-operation sequences and resolves target arguments from visible public records. Both public policies report seen-versus-held-out gaps beside the ceiling.

The learning demonstration is intentionally constrained: `AttachmentWorkflowEnv` asks a tabular Q-learner to execute search → attachment routing → confirmation over three environment steps. It reuses `WorkspaceState`, performs a real attachment-save mutation, and creates a threaded confirmation email. The observation represents workflow phase and target destination; the five actions include discovery, three destinations, and confirmation. Q-learning trains with temporal bootstrapping and reports a 90-episode held-out evaluation plus a 25-episode rolling curve. This closes a multi-step RL loop without overstating a tiny tabular demo as a solution to long-horizon workspace control.

## Next improvements

The next research-grade upgrades are an open-ended argument generator instead of a bounded visible vocabulary, a full role/ACL graph with delegation and expiring access, semantic/citation-aware document verification, and a neural sequence policy trained on a larger curriculum. The held-out split already reserves compositional templates; a stronger version would additionally hold out entire policy rules and document schemas.