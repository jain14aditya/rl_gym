"""A reproducible tabular Q-learning workflow over real workspace mutations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from workspace_rl_gym.models import Attachment, OWNER, WorkspaceState


class AttachmentWorkflowEnv(gym.Env):
    """Constrained three-step slice: discover, route, then confirm an attachment."""

    def __init__(self) -> None:
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Discrete(9)
        self.world = WorkspaceState()
        self.target = 0
        self.phase = 0
        self.steps = 0
        self.folder_ids: List[str] = []
        self.email_id = ""
        self.attachment_id = ""

    def reset(self, *, seed: int | None = None, options: Dict | None = None) -> Tuple[int, Dict]:
        super().reset(seed=seed)
        self.world = WorkspaceState()
        self.folder_ids = [self.world.add_folder(name) for name in ("Finance", "Product", "Legal")]
        self.target = int(self.np_random.integers(0, 3))
        self.phase = 0
        self.steps = 0
        attachment = Attachment(self.world.fresh_id("attachment"), "routing.pdf", "Route this attachment.")
        self.email_id = self.world.add_email("sender@acme.test", [OWNER], "Route attachment", "Route it.", [attachment])
        self.attachment_id = attachment.id
        return self._observation(), {"workflow": "search -> save_attachment -> reply"}

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict]:
        self.steps += 1
        success = False
        if self.phase == 0 and action == 0:
            self.world.search_emails("route")
            self.phase = 1
            reward = 0.05
        elif self.phase == 1 and action == self.target + 1:
            self.world.save_attachment(self.email_id, self.attachment_id, self.folder_ids[self.target])
            self.phase = 2
            reward = 0.20
        elif self.phase == 2 and action == 4:
            original = self.world.emails[self.email_id]
            self.world.add_email(OWNER, [original.sender], "Re: Route attachment", "The attachment has been filed.", thread_id=original.thread_id, reply_to_id=original.id)
            success = True
            reward = 1.0
        else:
            reward = -0.20
        terminated = success
        truncated = self.steps >= 6 and not terminated
        if truncated:
            reward -= 0.50
        return self._observation(), reward, terminated, truncated, {"success": success, "phase": self.phase}

    def _observation(self) -> int:
        return self.phase * 3 + self.target


@dataclass
class TrainingResult:
    curve: List[Dict[str, float]]
    evaluation_success: float
    q_table: List[List[float]]


def train_q_learning(episodes: int = 1_200, seed: int = 7) -> TrainingResult:
    env = AttachmentWorkflowEnv()
    rng = np.random.default_rng(seed)
    q_values = np.zeros((9, 5), dtype=float)
    alpha, gamma = 0.30, 0.95
    rewards: List[float] = []
    curve: List[Dict[str, float]] = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        epsilon = max(0.03, 0.50 * (1 - episode / episodes))
        episode_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(rng.integers(env.action_space.n)) if rng.random() < epsilon else int(np.argmax(q_values[state]))
            next_state, reward, terminated, truncated, _ = env.step(action)
            bootstrap = 0.0 if terminated or truncated else gamma * np.max(q_values[next_state])
            q_values[state, action] += alpha * (reward + bootstrap - q_values[state, action])
            state = next_state
            episode_reward += reward
        rewards.append(episode_reward)
        if (episode + 1) % 25 == 0:
            curve.append({"episode": float(episode + 1), "mean_reward": float(np.mean(rewards[-25:]))})
    correct = 0
    for episode in range(90):
        state, _ = env.reset(seed=seed + 10_000 + episode)
        terminated = truncated = False
        while not (terminated or truncated):
            next_state, _, terminated, truncated, info = env.step(int(np.argmax(q_values[state])))
            state = next_state
        correct += int(info["success"])
    return TrainingResult(curve, correct / 90, q_values.tolist())