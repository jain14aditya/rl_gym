"""Structured-action adapter over the discovery-safe workspace tool catalog."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from workspace_rl_gym.env import MAX_ACTIONS, WorkspaceEnv


class ParameterizedWorkspaceEnv(gym.Env):
    """Expose a tool index and three argument indices instead of a flat action index.

    ``info['parameter_catalog']`` describes the visible action candidates. A structured
    action selects one candidate by supplying its tool and ordered argument indexes. The
    adapter intentionally derives candidates from ``WorkspaceEnv`` so hidden workspace
    identifiers remain unavailable until discovery exposes them.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, family: Optional[str] = None, max_steps: int = 16) -> None:
        super().__init__()
        self.base_env = WorkspaceEnv(family=family, max_steps=max_steps)
        self.action_space = spaces.Dict(
            {
                "tool": spaces.Discrete(MAX_ACTIONS),
                "arg0": spaces.Discrete(MAX_ACTIONS),
                "arg1": spaces.Discrete(MAX_ACTIONS),
                "arg2": spaces.Discrete(MAX_ACTIONS),
            }
        )
        self.observation_space = self.base_env.observation_space
        self._parameter_catalog: List[Dict[str, Any]] = []

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        observation, info = self.base_env.reset(seed=seed, options=options)
        return observation, self._build_info(info)

    def step(self, action: Dict[str, int]) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError("action must conform to the parameterized Dict action space")
        flat_action = self._resolve_action(action)
        observation, reward, terminated, truncated, info = self.base_env.step(flat_action)
        return observation, reward, terminated, truncated, self._build_info(info)

    def render(self) -> str:
        return self.base_env.render()

    def _build_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        self._parameter_catalog = []
        tool_indexes: Dict[str, int] = {}
        argument_indexes: Dict[str, int] = {}
        for candidate in info["action_catalog"]:
            tool = candidate["name"]
            tool_index = tool_indexes.setdefault(tool, len(tool_indexes))
            values = tuple(candidate["args"].values())
            argument_ids = []
            for value in values[:3]:
                argument_ids.append(argument_indexes.setdefault(value, len(argument_indexes)))
            self._parameter_catalog.append(
                {
                    "flat_index": candidate["index"],
                    "tool": tool,
                    "tool_index": tool_index,
                    "args": candidate["args"],
                    "argument_indexes": argument_ids,
                }
            )
        return {
            "parameter_catalog": self._parameter_catalog,
            "tools": list(tool_indexes),
            "arguments": list(argument_indexes),
            "remaining_steps": info["remaining_steps"],
        }

    def _resolve_action(self, action: Dict[str, int]) -> int:
        requested_arguments = [int(action["arg0"]), int(action["arg1"]), int(action["arg2"])]
        for candidate in self._parameter_catalog:
            required = candidate["argument_indexes"]
            if candidate["tool_index"] == int(action["tool"]) and requested_arguments[:len(required)] == required:
                return int(candidate["flat_index"])
        return MAX_ACTIONS - 1