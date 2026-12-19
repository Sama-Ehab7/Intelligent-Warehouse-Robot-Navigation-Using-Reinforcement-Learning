"""Fixed-policy baseline wrapper for Online RL comparison (Bonus Challenge 3)."""

from __future__ import annotations

import copy
import random

import numpy as np

from environment.actions import Action


class FixedPolicyAgent:
    """Frozen greedy baseline that uses a pre-trained policy without updating it."""

    is_learning = False

    def __init__(self, base_agent, seed=None):
        if base_agent is None or not callable(getattr(base_agent, "get_q_values", None)):
            raise TypeError("base_agent must implement get_q_values(state)")
        self.base_agent = copy.deepcopy(base_agent)
        self.actions = list(Action)
        self.random = random.Random(seed)
        self.q_table = getattr(self.base_agent, "q_table", {})
        self.updates_applied = 0

    def get_q_values(self, state):
        values = np.asarray(self.base_agent.get_q_values(state), dtype=float)
        return values.copy()

    def choose_action(self, state, training=False):
        values = self.get_q_values(state)
        best = np.flatnonzero(values == np.max(values))
        return self.actions[int(self.random.choice(best.tolist()))]

    def update(self, *args, **kwargs):
        """Fixed policy never updates its Q-values."""
        return 0.0

    def end_episode(self, total_reward=0.0, success=False, steps=0):
        """No-op hook for API parity with OnlineRLAgent."""
        return None
