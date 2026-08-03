import random

import pytest
from gymnasium.utils.env_checker import check_env

from workspace_rl_gym.env import WorkspaceEnv
from workspace_rl_gym.models import WorkspaceState
from workspace_rl_gym.parameterized import ParameterizedWorkspaceEnv
from workspace_rl_gym.agents import BehaviorClonedToolAgent, train_behavior_cloned_agent
from workspace_rl_gym.tasks import FAMILIES, HELD_OUT_TEMPLATES, TEMPLATE_FAMILIES, TRAIN_TEMPLATES, build_task, split_cases, verify
from workspace_rl_gym.training import AttachmentWorkflowEnv, train_q_learning


def test_workspace_rejects_dangling_mutations() -> None:
    world = WorkspaceState()
    with pytest.raises(ValueError, match="unknown folder"):
        world.add_file("bad.txt", "nope", "missing")
    with pytest.raises(ValueError, match="unknown email"):
        world.save_attachment("missing", "attachment", "root")


def test_file_permissions_preserve_owner_access_and_allow_revocation() -> None:
    world = WorkspaceState()
    file_id = world.add_file("brief.txt", "approved")
    with pytest.raises(ValueError, match="owner"):
        world.share_file(file_id, "agent@acme.test")
    world.share_file(file_id, "reviewer@acme.test")
    assert world.files[file_id].shared_with == {"reviewer@acme.test"}
    with pytest.raises(ValueError, match="owner"):
        world.revoke_file_access(file_id, "agent@acme.test")
    world.revoke_file_access(file_id, "reviewer@acme.test")
    assert not world.files[file_id].shared_with
    world.validate()


def test_confidential_document_policy_and_rich_metadata() -> None:
    world = WorkspaceState()
    file_id = world.add_file(
        "strategy.pdf", "confidential strategy", classification="confidential",
        mime_type="application/pdf", tags=("strategy", "restricted"),
    )
    with pytest.raises(ValueError, match="violates policy"):
        world.share_file(file_id, "employee@acme.test")
    world.share_file(file_id, "legal@acme.test")
    assert world.files[file_id].mime_type == "application/pdf"
    assert world.files[file_id].tags == {"strategy", "restricted"}


def test_undo_restores_previous_committed_workspace_state() -> None:
    world = WorkspaceState()
    file_id = world.add_file("brief.txt", "approved")
    folder_id = world.add_folder("Archive")
    world.move_file(file_id, folder_id)
    world.undo()
    assert world.files[file_id].folder_id == "root"
    world.validate()


def test_episode_undo_cannot_revert_generated_task_setup() -> None:
    env = WorkspaceEnv()
    _, info = env.reset(seed=8, options={"task_seed": 8, "template": "retrieve_file"})
    undo_index = next(item["index"] for item in info["action_catalog"] if item["name"] == "undo")
    _, reward, _, _, _ = env.step(undo_index)
    assert reward < 0
    assert "no committed mutation" in env.last_result
    env.world.validate()


@pytest.mark.parametrize("template", tuple(TEMPLATE_FAMILIES))
def test_reference_plan_verifies_for_every_template(template: str) -> None:
    env = WorkspaceEnv()
    _, info = env.reset(seed=12, options={"task_seed": 12, "template": template})
    for operation in env.task.reference_plan:
        index = next(item["index"] for item in info["action_catalog"] if item["name"] == operation.name and item["args"] == operation.args)
        _, _, terminated, truncated, info = env.step(index)
        if terminated or truncated:
            break
    success, _ = verify(env.task, env.world)
    assert success
    assert terminated


def test_verifier_rejects_collateral_workspace_mutation() -> None:
    world, task = build_task(5, template="retrieve_file")
    protected_file_id = next(iter(task.protected_files))
    world.archive_file(protected_file_id)
    success, details = verify(task, world)
    assert not success
    assert details["integrity"] is False
    assert "protected file changed" in details["violations"][0]


def test_held_out_cases_reserve_entire_templates() -> None:
    seen, unseen = split_cases(12)
    assert {template for _, template in seen} <= set(TRAIN_TEMPLATES)
    assert {template for _, template in unseen} <= set(HELD_OUT_TEMPLATES)
    assert {template for _, template in seen}.isdisjoint({template for _, template in unseen})


def test_cross_app_actions_require_discovery_and_info_hides_task_identity() -> None:
    env = WorkspaceEnv()
    _, info = env.reset(seed=9, options={"task_seed": 9, "template": "cross_save_reply"})
    action_names = {item["name"] for item in info["action_catalog"]}
    assert "save_attachment" not in action_names
    assert "reply" not in action_names
    assert not any(key.startswith("task_") for key in info)
    assert "event" not in info

    search_index = next(item["index"] for item in info["action_catalog"] if item["name"] == "search_emails")
    _, _, _, _, info = env.step(search_index)
    assert "save_attachment" in {item["name"] for item in info["action_catalog"]}


def test_random_action_sequences_preserve_workspace_invariants() -> None:
    rng = random.Random(23)
    templates = tuple(TEMPLATE_FAMILIES)
    for episode in range(24):
        env = WorkspaceEnv()
        env.reset(seed=episode, options={"task_seed": episode, "template": templates[episode % len(templates)]})
        for _ in range(20):
            action = rng.randrange(env.action_space.n)
            _, _, terminated, truncated, _ = env.step(action)
            env.world.validate()
            if terminated or truncated:
                break


def test_scheduled_mail_is_seeded_visible_and_verifier_accounted() -> None:
    env = WorkspaceEnv()
    _, info = env.reset(seed=3, options={"task_seed": 3, "template": "retrieve_file"})
    first_action = info["action_catalog"][0]["index"]
    _, _, _, _, info = env.step(first_action)
    _, _, _, _, _ = env.step(info["action_catalog"][0]["index"])
    assert env.task.delivered_event_count == 1
    assert "scheduled email(s) arrived" in env.trajectory[-1]["outcome"]
    env.world.validate()


def test_reset_is_reproducible() -> None:
    first_world, first_task = build_task(42, "cross_app")
    second_world, second_task = build_task(42, "cross_app")
    assert first_task.instruction == second_task.instruction
    assert first_world.emails == second_world.emails


def test_invalid_action_is_nonterminal_and_penalized() -> None:
    env = WorkspaceEnv(family="retrieve")
    env.reset(seed=1, options={"task_seed": 1})
    _, reward, terminated, truncated, _ = env.step(127)
    assert reward < 0
    assert not terminated and not truncated


def test_q_learning_learns_attachment_routes() -> None:
    result = train_q_learning(episodes=150, seed=3)
    assert result.evaluation_success > 0.9
    assert result.curve[-1]["mean_reward"] > 0.5


def test_workspace_env_satisfies_gymnasium_contract() -> None:
    check_env(WorkspaceEnv(family="retrieve"), skip_render_check=True)


def test_attachment_workflow_satisfies_gymnasium_contract() -> None:
    check_env(AttachmentWorkflowEnv(), skip_render_check=True)


def test_parameterized_env_satisfies_gymnasium_contract() -> None:
    check_env(ParameterizedWorkspaceEnv(), skip_render_check=True)


def test_parameterized_env_selects_public_catalog_candidate() -> None:
    env = ParameterizedWorkspaceEnv()
    _, info = env.reset(seed=4, options={"task_seed": 4, "template": "retrieve_file"})
    candidate = info["parameter_catalog"][0]
    action = {"tool": candidate["tool_index"], "arg0": 0, "arg1": 0, "arg2": 0}
    _, reward, _, _, _ = env.step(action)
    assert reward == pytest.approx(-0.01)


def test_behavior_cloned_agent_trains_only_from_seen_cases() -> None:
    seen, unseen = split_cases(12)
    agent = train_behavior_cloned_agent(seen)
    assert isinstance(agent, BehaviorClonedToolAgent)
    assert agent.model()
    assert all(template not in " ".join(agent.model()) for _, template in unseen)