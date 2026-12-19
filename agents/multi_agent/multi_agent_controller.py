"""Independent Q-Learning Multi-Agent RL Controller (Bonus Challenge 2)."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np

from environment.actions import Action


class MultiAgentController:
    """Manages independent peer-aware Q-Learning policies for >=2 warehouse robots."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        agent_ids=("robot_0", "robot_1"),
        learning_rate=0.2,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.996,
        min_epsilon=0.02,
        seed=None,
    ):
        self.agent_ids = list(agent_ids)
        self.lr = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.actions = list(Action)
        self.q_tables = {aid: {} for aid in self.agent_ids}
        self.random = random.Random(seed)

    @staticmethod
    def extract_state_key(obs):
        """Compact peer-aware state capturing position, local obstacles, battery tier, and nearest peer."""
        x, y = obs.robot_position
        grid = obs.grid
        h, w = grid.shape
        others = set(getattr(obs, "other_robots", ()))

        blocked_mask = 0
        for bit, (dx, dy) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                blocked_mask |= 1 << bit
            elif int(grid[ny, nx]) in (1, 4, 6, 7) or (nx, ny) in others:
                blocked_mask |= 1 << bit

        # Relative coarse direction to nearest peer robot within Manhattan distance 3
        peer_rel = (0, 0)
        if others:
            nearest = min(others, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
            dist = abs(nearest[0] - x) + abs(nearest[1] - y)
            if dist <= 3:
                dx = int(np.sign(nearest[0] - x))
                dy = int(np.sign(nearest[1] - y))
                peer_rel = (dx, dy)

        battery_tier = 0 if obs.battery_level <= 25 else 1
        return (obs.robot_position, obs.goal_position, blocked_mask, peer_rel, battery_tier)

    def _ensure_values(self, agent_id, state_key):
        table = self.q_tables[agent_id]
        if state_key not in table:
            table[state_key] = np.zeros(len(self.actions), dtype=float)
        return table[state_key]

    def get_q_values(self, agent_id, obs):
        key = self.extract_state_key(obs)
        vals = self.q_tables[agent_id].get(key)
        if vals is None:
            return np.zeros(len(self.actions), dtype=float)
        return np.asarray(vals, dtype=float).copy()

    def choose_actions(self, observations, training=True):
        """Select simultaneous actions for all robots."""
        actions = {}
        for aid in self.agent_ids:
            obs = observations[aid]
            if obs.robot_position == obs.goal_position:
                actions[aid] = Action.WAIT
                continue
            if training and self.random.random() < self.epsilon:
                actions[aid] = self.random.choice(self.actions)
            else:
                vals = self.get_q_values(aid, obs)
                best = np.flatnonzero(vals == np.max(vals))
                actions[aid] = self.actions[int(self.random.choice(best.tolist()))]
        return actions

    def update(self, observations, actions, rewards, next_observations, agent_dones, global_done):
        """Perform independent Q-Learning TD updates for every robot."""
        for aid in self.agent_ids:
            s_key = self.extract_state_key(observations[aid])
            current = self._ensure_values(aid, s_key)
            act_idx = int(Action(actions[aid]))
            target = float(rewards[aid])
            if not (global_done or agent_dones.get(aid, False)):
                ns_key = self.extract_state_key(next_observations[aid])
                next_vals = self._ensure_values(aid, ns_key)
                target += self.gamma * float(np.max(next_vals))
            current[act_idx] += self.lr * (target - current[act_idx])

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def save(self, path, overwrite=False):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if overwrite else "xb"
        payload = {
            "format": "warehouse_multi_agent_iql",
            "version": self.FORMAT_VERSION,
            "agent_ids": self.agent_ids,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "q_tables": self.q_tables,
            "random_state": self.random.getstate(),
        }
        with dest.open(mode) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load MultiAgentController from {path}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "warehouse_multi_agent_iql":
            raise ValueError(f"Unsupported MultiAgentController file: {path}")

        ctrl = cls(
            agent_ids=payload["agent_ids"],
            learning_rate=payload["lr"],
            discount_factor=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_decay=payload["epsilon_decay"],
            min_epsilon=payload["min_epsilon"],
        )
        ctrl.q_tables = {
            aid: {k: np.asarray(v, dtype=float).copy() for k, v in table.items()}
            for aid, table in payload["q_tables"].items()
        }
        ctrl.random.setstate(payload["random_state"])
        return ctrl
