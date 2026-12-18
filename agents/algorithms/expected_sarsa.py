
"""Tabular Expected SARSA agent for warehouse navigation."""

import pickle
import random
from pathlib import Path

import numpy as np

from environment.actions import Action


class ExpectedSARSAAgent:

    FORMAT_VERSION = 1

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01,
        seed=None,
    ):
        if not 0 <= learning_rate <= 1:
            raise ValueError("learning_rate must be between 0 and 1")
        if not 0 <= discount_factor <= 1:
            raise ValueError("discount_factor must be between 0 and 1")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        if not 0 <= epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be between 0 and 1")
        if not 0 <= min_epsilon <= epsilon:
            raise ValueError("min_epsilon must be between 0 and epsilon")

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
            raise TypeError(
                "state.to_key() must return a hashable value"
            ) from exc

        return key

    def _ensure_values(self, state):
        key = self._state_key(state)

        if key not in self.q_table:
            self.q_table[key] = np.zeros(
                len(self.actions), dtype=float
            )

        return self.q_table[key]

    def get_q_values(self, state):
        values = self.q_table.get(self._state_key(state))

        if values is None:
            return np.zeros(len(self.actions), dtype=float)

        values = np.asarray(values, dtype=float)

        if values.shape != (len(self.actions),):
            raise ValueError("Stored Q-values have an invalid shape")

        return values.copy()

    def choose_action(self, state, training=True):
        if training and self.random.random() < self.epsilon:
            return self.random.choice(self.actions)

        values = self.get_q_values(state)
        best_actions = np.flatnonzero(values == np.max(values))

        selected = self.random.choice(best_actions.tolist())

        return self.actions[selected]

    def expected_value(self, state):
        """Calculate the expected next-state Q-value under epsilon-greedy policy."""

        values = self.get_q_values(state)

        best_actions = np.flatnonzero(
            values == np.max(values)
        )

        probabilities = np.full(
            len(self.actions),
            self.epsilon / len(self.actions),
            dtype=float,
        )

        probabilities[best_actions] += (
            (1.0 - self.epsilon) / len(best_actions)
        )

        return float(np.dot(probabilities, values))

    def update(self, state, action, reward, next_state=None, done=False):
        """Apply one Expected SARSA update."""

        try:
            action = Action(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid action: {action}") from exc

        current_values = self._ensure_values(state)
        action_index = int(action)

        target = float(reward)

        if not done:
            if next_state is None:
                raise ValueError(
                    "next_state is required for non-terminal updates"
                )

            target += self.gamma * self.expected_value(next_state)

        current_values[action_index] += self.lr * (
            target - current_values[action_index]
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )

        return self.epsilon

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format": "warehouse_expected_sarsa",
            "version": self.FORMAT_VERSION,
            "actions": [
                (action.name, int(action))
                for action in self.actions
            ],
            "learning_rate": self.lr,
            "discount_factor": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "q_table": self.q_table,
            "random_state": self.random.getstate(),
        }

        with path.open("xb") as stream:
            pickle.dump(
                payload,
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError,
                AttributeError, ValueError) as exc:
            raise ValueError(
                f"Could not load Expected SARSA model: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError("Invalid Expected SARSA model")

        if payload.get("format") != "warehouse_expected_sarsa":
            raise ValueError("Unsupported model format")

        if payload.get("version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported model version")

        expected_actions = [
            (action.name, int(action))
            for action in Action
        ]

        if payload.get("actions") != expected_actions:
            raise ValueError("Model action mapping is incompatible")

        agent = cls(
            learning_rate=payload["learning_rate"],
            discount_factor=payload["discount_factor"],
            epsilon=payload["epsilon"],
            epsilon_decay=payload["epsilon_decay"],
            min_epsilon=payload["min_epsilon"],
        )

        table = payload.get("q_table")

        if not isinstance(table, dict):
            raise ValueError("Invalid Q-table")

        for key, values in table.items():
            array = np.asarray(values, dtype=float)

            if array.shape != (len(agent.actions),):
                raise ValueError("Invalid Q-value vector")

            agent.q_table[key] = array.copy()

        try:
            agent.random.setstate(payload["random_state"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid random state") from exc

        return agent
