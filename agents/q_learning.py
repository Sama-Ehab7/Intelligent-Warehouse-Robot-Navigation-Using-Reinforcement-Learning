"""Tabular off-policy Q-Learning agent for the warehouse environment."""

import os
import pickle
import random

import numpy as np

from environment.actions import Action


class QLearningAgent:

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=None,
        seed=None,
    ):
        if min_epsilon is None:
            min_epsilon = min(0.01, float(epsilon))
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

        self.q_table = {}
        self.actions = list(Action)
        self.random = random.Random(seed)

    def _rng(self):
        rng = getattr(self, "random", None)
        if rng is None:
            rng = random.Random()
            self.random = rng
        return rng

    def get_q_values(self, state):
        key = state.to_key()

        if key not in self.q_table:
            self.q_table[key] = np.zeros(len(self.actions), dtype=float)

        return self.q_table[key]

    def choose_action(self, state, training=True):
        rng = self._rng()
        if training and rng.random() < self.epsilon:
            return rng.choice(self.actions)

        q_values = self.get_q_values(state)
        best_actions = np.flatnonzero(q_values == np.max(q_values))

        return self.actions[int(rng.choice(best_actions.tolist()))]

    def update(self, state, action, reward, next_state, done):
        try:
            action = Action(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid action: {action}") from exc

        current_values = self.get_q_values(state)
        action_index = int(action)

        if done:
            target = float(reward)
        else:
            if next_state is None:
                raise ValueError("next_state is required for non-terminal updates")
            next_values = self.get_q_values(next_state)
            target = float(reward) + self.gamma * float(np.max(next_values))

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
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        try:
            with open(path, "rb") as file:
                agent = pickle.load(file)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load Q-Learning model from {path}: {exc}") from exc

        if not isinstance(agent, QLearningAgent):
            raise ValueError(f"File is not a valid QLearningAgent model: {path}")

        if not hasattr(agent, "random"):
            agent.random = random.Random()

        return agent
