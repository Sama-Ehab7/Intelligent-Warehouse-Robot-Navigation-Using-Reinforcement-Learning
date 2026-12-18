
import random
import pickle
import os

import numpy as np

from environment.actions import Action


class QLearningAgent:

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01
    ):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.q_table = {}
        self.actions = list(Action)

    def get_q_values(self, state):
        key = state.to_key()

        if key not in self.q_table:
            self.q_table[key] = np.zeros(len(self.actions))

        return self.q_table[key]

    def choose_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.choice(self.actions)

        q_values = self.get_q_values(state)
        best_actions = np.flatnonzero(q_values == np.max(q_values))

        return self.actions[random.choice(best_actions.tolist())]

    def update(self, state, action, reward, next_state, done):
        current_values = self.get_q_values(state)
        action_index = int(action)

        if done:
            target = reward
        else:
            next_values = self.get_q_values(next_state)
            target = reward + self.gamma * np.max(next_values)

        current_values[action_index] += self.lr * (
            target - current_values[action_index]
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        with open(path, "rb") as file:
            return pickle.load(file)
