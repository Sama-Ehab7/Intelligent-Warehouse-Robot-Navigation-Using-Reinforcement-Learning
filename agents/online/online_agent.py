"""Continuous Online Reinforcement Learning agent (Bonus Challenge 3)."""

from __future__ import annotations

import copy
import pickle
import random
from pathlib import Path

import numpy as np

from agents.expected_sarsa import ExpectedSARSAAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.actions import Action


class OnlineRLAgent:
    """Continuously adapts a pre-trained tabular RL agent from new experiences.

    Preserves the pre-trained Q-table without restarting training, performs
    incremental TD updates on every new transition, and dynamically boosts
    exploration when unexpected drops in performance or collisions occur
    (e.g., after environmental shifts such as new obstacles or blockages).
    """

    FORMAT_VERSION = 1
    is_learning = True

    def __init__(
        self,
        base_agent,
        online_learning_rate=0.2,
        online_epsilon=0.15,
        epsilon_decay=0.99,
        min_epsilon=0.02,
        boost_epsilon=0.35,
        replay_steps=4,
        replay_capacity=2000,
        seed=None,
    ):
        if base_agent is None or not callable(getattr(base_agent, "get_q_values", None)):
            raise TypeError("base_agent must implement get_q_values(state)")
        if not 0 < online_learning_rate <= 1:
            raise ValueError("online_learning_rate must be in (0, 1]")
        if not 0 <= min_epsilon <= online_epsilon <= 1:
            raise ValueError("min_epsilon <= online_epsilon must lie in [0, 1]")

        # Deep-copy base agent so original loaded model is never mutated.
        self.agent = copy.deepcopy(base_agent)
        self.algorithm = type(self.agent).__name__
        self.actions = list(Action)
        self.lr = float(online_learning_rate)
        self.gamma = float(getattr(self.agent, "gamma", 0.95))
        self.epsilon = float(online_epsilon)
        self.base_online_epsilon = float(online_epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.boost_epsilon = float(boost_epsilon)
        self.replay_steps = int(replay_steps)
        self.replay_capacity = int(replay_capacity)
        self.replay_buffer = []
        self.random = random.Random(seed)

        # Ensure underlying tabular Q-table exists.
        if not hasattr(self.agent, "q_table") or not isinstance(self.agent.q_table, dict):
            self.agent.q_table = {}
        self.q_table = self.agent.q_table

        # Preserve initial state count for diagnostics.
        self.initial_state_count = len(self.q_table)
        # Compact residual Q-table keyed by (robot_pos, battery_bucket, local_blocked_mask)
        # enables rapid generalization across battery levels and temporary blockages during online adaptation.
        self.residual_q_table = {}
        self.updates_applied = 0
        self.episode_updates = 0
        self.episode_q_delta = 0.0
        self.adaptation_history = []
        self._recent_successes = []
        self._recent_rewards = []

    @classmethod
    def from_model_file(cls, model_path, agent_type="q_learning", **kwargs):
        """Load a pre-trained model file into an OnlineRLAgent without altering the file."""
        loaders = {
            "q_learning": QLearningAgent.load,
            "sarsa": SARSAAgent.load,
            "expected_sarsa": ExpectedSARSAAgent.load,
        }
        key = str(agent_type).lower().replace("-", "_").replace(" ", "_")
        if key not in loaders:
            raise ValueError(f"Unsupported agent_type: {agent_type}")
        base_agent = loaders[key](str(model_path))
        return cls(base_agent, **kwargs)

    @staticmethod
    def _compact_key(state):
        x, y = state.robot_position
        grid = state.grid
        h, w = grid.shape
        blocked_mask = 0
        for bit, (dx, dy) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                blocked_mask |= 1 << bit
            elif int(grid[ny, nx]) in (1, 4, 6, 7):
                blocked_mask |= 1 << bit
        battery_bucket = int(state.battery_level) // 20
        return (state.robot_position, battery_bucket, blocked_mask)

    def _ensure_values(self, state):
        key = state.to_key()
        if key not in self.q_table:
            self.q_table[key] = np.zeros(len(self.actions), dtype=float)
        return self.q_table[key]

    def get_q_values(self, state):
        exact = self.q_table.get(state.to_key())
        base_vals = (
            np.asarray(exact, dtype=float).copy()
            if exact is not None
            else np.zeros(len(self.actions), dtype=float)
        )
        res = self.residual_q_table.get(self._compact_key(state))
        if res is not None:
            base_vals = base_vals + np.asarray(res, dtype=float)
        return base_vals

    def choose_action(self, state, training=True):
        if training and self.random.random() < self.epsilon:
            return self.random.choice(self.actions)
        values = self.get_q_values(state)
        best = np.flatnonzero(values == np.max(values))
        return self.actions[int(self.random.choice(best.tolist()))]

    def _td_step(
        self,
        state_key,
        compact_key,
        action_index,
        reward,
        next_state_key,
        next_compact_key,
        done,
        next_action_index=None,
    ):
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(len(self.actions), dtype=float)
        if compact_key not in self.residual_q_table:
            self.residual_q_table[compact_key] = np.zeros(len(self.actions), dtype=float)

        exact_current = self.q_table[state_key]
        res_current = self.residual_q_table[compact_key]
        old_total = float(exact_current[action_index] + res_current[action_index])

        target = float(reward)
        if not done and next_state_key is not None:
            next_exact = self.q_table.get(next_state_key)
            next_res = self.residual_q_table.get(next_compact_key)
            next_values = np.zeros(len(self.actions), dtype=float)
            if next_exact is not None:
                next_values += next_exact
            if next_res is not None:
                next_values += next_res

            if isinstance(self.agent, SARSAAgent) and next_action_index is not None:
                target += self.gamma * float(next_values[next_action_index])
            elif isinstance(self.agent, ExpectedSARSAAgent):
                best = np.flatnonzero(next_values == np.max(next_values))
                probs = np.full(len(self.actions), self.epsilon / len(self.actions), dtype=float)
                probs[best] += (1.0 - self.epsilon) / len(best)
                target += self.gamma * float(np.dot(probs, next_values))
            else:
                target += self.gamma * float(np.max(next_values))

        td_error = target - old_total
        # Split update across exact state table (30%) and generalizing residual table (70%)
        exact_current[action_index] += 0.3 * self.lr * td_error
        res_current[action_index] += 0.7 * self.lr * td_error
        new_total = float(exact_current[action_index] + res_current[action_index])
        return abs(new_total - old_total)

    def update(self, state, action, reward, next_state=None, done=False, next_action=None):
        """Apply one online TD update plus optional experience replay and return |delta Q|."""
        action = Action(action)
        action_index = int(action)
        state_key = state.to_key()
        compact_key = self._compact_key(state)
        next_state_key = next_state.to_key() if next_state is not None else None
        next_compact_key = self._compact_key(next_state) if next_state is not None else None
        next_action_index = int(Action(next_action)) if next_action is not None else None

        delta = self._td_step(
            state_key,
            compact_key,
            action_index,
            reward,
            next_state_key,
            next_compact_key,
            done,
            next_action_index,
        )

        # Store transition in bounded replay buffer for rapid online adaptation.
        if self.replay_capacity > 0:
            self.replay_buffer.append(
                (
                    state_key,
                    compact_key,
                    action_index,
                    float(reward),
                    next_state_key,
                    next_compact_key,
                    bool(done),
                    next_action_index,
                )
            )
            if len(self.replay_buffer) > self.replay_capacity:
                self.replay_buffer.pop(0)

            for _ in range(min(self.replay_steps, len(self.replay_buffer))):
                sample = self.random.choice(self.replay_buffer)
                self._td_step(*sample)

        # Sync underlying agent epsilon/lr metadata.
        if hasattr(self.agent, "epsilon"):
            self.agent.epsilon = self.epsilon

        self.updates_applied += 1
        self.episode_updates += 1
        self.episode_q_delta += delta
        return delta

    def end_episode(self, total_reward, success, steps):
        """Record episode adaptation metrics and adapt exploration rate."""
        self._recent_successes.append(bool(success))
        self._recent_successes = self._recent_successes[-10:]
        self._recent_rewards.append(float(total_reward))
        self._recent_rewards = self._recent_rewards[-10:]

        # Detect sudden performance degradation -> temporarily boost exploration to adapt.
        if len(self._recent_successes) >= 3 and sum(self._recent_successes[-3:]) == 0:
            self.epsilon = max(self.epsilon, self.boost_epsilon)
        else:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        record = {
            "episode": len(self.adaptation_history) + 1,
            "total_reward": float(total_reward),
            "success": bool(success),
            "steps": int(steps),
            "epsilon": float(self.epsilon),
            "updates_applied": int(self.episode_updates),
            "q_delta_sum": float(self.episode_q_delta),
            "q_table_size": len(self.q_table),
        }
        self.adaptation_history.append(record)
        self.episode_updates = 0
        self.episode_q_delta = 0.0
        return record

    def save(self, path, overwrite=False):
        """Persist the continuously adapted policy and history."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if overwrite else "xb"
        payload = {
            "format": "warehouse_online_rl",
            "version": self.FORMAT_VERSION,
            "algorithm": self.algorithm,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "base_online_epsilon": self.base_online_epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "boost_epsilon": self.boost_epsilon,
            "initial_state_count": self.initial_state_count,
            "updates_applied": self.updates_applied,
            "adaptation_history": self.adaptation_history,
            "residual_q_table": self.residual_q_table,
            "agent": self.agent,
            "random_state": self.random.getstate(),
        }
        with dest.open(mode) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Reload a previously saved OnlineRLAgent."""
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load OnlineRLAgent from {path}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "warehouse_online_rl":
            raise ValueError(f"Unsupported OnlineRLAgent file format: {path}")

        instance = cls(
            base_agent=payload["agent"],
            online_learning_rate=payload["lr"],
            online_epsilon=payload["epsilon"],
            epsilon_decay=payload["epsilon_decay"],
            min_epsilon=payload["min_epsilon"],
            boost_epsilon=payload["boost_epsilon"],
        )
        instance.gamma = float(payload["gamma"])
        instance.base_online_epsilon = float(payload["base_online_epsilon"])
        instance.initial_state_count = int(payload["initial_state_count"])
        instance.updates_applied = int(payload["updates_applied"])
        instance.adaptation_history = list(payload.get("adaptation_history", []))
        instance.residual_q_table = {
            k: np.asarray(v, dtype=float).copy()
            for k, v in payload.get("residual_q_table", {}).items()
        }
        if "random_state" in payload:
            instance.random.setstate(payload["random_state"])
        return instance
