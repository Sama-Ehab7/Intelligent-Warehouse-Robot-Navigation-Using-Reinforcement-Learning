"""Tabular on-policy SARSA agent for the warehouse environment."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np

from environment.actions import Action


class SARSAAgent:
    """Epsilon-greedy tabular SARSA with the shared ``Action`` ordering."""

    FORMAT_VERSION = 1

    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=1.0,
                 epsilon_decay=0.995, min_epsilon=0.01, seed=None):
        if not 0 <= learning_rate <= 1 or not 0 <= discount_factor <= 1:
            raise ValueError("learning_rate and discount_factor must be between 0 and 1")
        if not 0 <= epsilon <= 1 or not 0 <= min_epsilon <= 1:
            raise ValueError("epsilon and min_epsilon must be between 0 and 1")
        if not 0 <= epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be between 0 and 1")
        if min_epsilon > epsilon:
            raise ValueError("min_epsilon cannot exceed epsilon")
        self.lr = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.actions = list(Action)
        self.q_table = {}
        self.random = random.Random(seed)

    @staticmethod
    def _state_key(state):
        key = state.to_key()
        try:
            hash(key)
        except TypeError as exc:
            raise TypeError("state.to_key() must return a hashable value") from exc
        return key

    def get_q_values(self, state):
        """Return a copy of Q(s, ·); unseen states do not mutate the table."""
        values = self.q_table.get(self._state_key(state))
        if values is None:
            return np.zeros(len(self.actions), dtype=float)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.actions),):
            raise ValueError("Stored Q-values do not match the shared action space")
        return values.copy()

    def _ensure_values(self, state):
        key = self._state_key(state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(len(self.actions), dtype=float)
        return self.q_table[key]

    def choose_action(self, state, training=True):
        if training and self.random.random() < self.epsilon:
            return self.random.choice(self.actions)
        values = self.get_q_values(state)
        best = np.flatnonzero(values == np.max(values))
        return self.actions[int(self.random.choice(best.tolist()))]

    def update(self, state, action, reward, next_state=None, next_action=None, done=False):
        """Apply one on-policy SARSA update using the sampled next action."""
        try:
            action = Action(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid action: {action}") from exc
        current = self._ensure_values(state)
        target = float(reward)
        if not done:
            if next_state is None or next_action is None:
                raise ValueError("next_state and next_action are required for non-terminal updates")
            try:
                next_action = Action(next_action)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid next_action: {next_action}") from exc
            target += self.gamma * self._ensure_values(next_state)[int(next_action)]
        index = int(action)
        current[index] += self.lr * (target - current[index])

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def save(self, path):
        """Save to a pickle file; refuse to replace an existing artifact."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "warehouse_sarsa", "version": self.FORMAT_VERSION,
            "actions": [(action.name, int(action)) for action in self.actions],
            "learning_rate": self.lr, "discount_factor": self.gamma,
            "epsilon": self.epsilon, "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon, "q_table": self.q_table,
            "random_state": self.random.getstate(),
        }
        # xb is atomic with respect to existence and avoids accidental overwrite.
        with path.open("xb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load SARSA model from {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != "warehouse_sarsa":
            raise ValueError("File is not a supported warehouse SARSA model")
        if payload.get("version") != cls.FORMAT_VERSION:
            raise ValueError(f"Unsupported SARSA model version: {payload.get('version')}")
        expected = [(action.name, int(action)) for action in Action]
        if payload.get("actions") != expected:
            raise ValueError("SARSA model action mapping is incompatible")
        agent = cls(payload["learning_rate"], payload["discount_factor"],
                    payload["epsilon"], payload["epsilon_decay"], payload["min_epsilon"])
        table = payload.get("q_table")
        if not isinstance(table, dict):
            raise ValueError("SARSA model has an invalid Q-table")
        for key, values in table.items():
            array = np.asarray(values, dtype=float)
            if array.shape != (len(agent.actions),):
                raise ValueError("SARSA model contains an incompatible Q-value vector")
            agent.q_table[key] = array.copy()
        try:
            agent.random.setstate(payload["random_state"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("SARSA model has an invalid random state") from exc
        return agent
