"""Goal-Conditioned Low-Level RL Agent executing primitive actions (Bonus Challenge 5)."""

from __future__ import annotations

import random

import numpy as np

from agents.hierarchical.subgoals import Subgoal
from environment.actions import Action


class LowLevelAgent:
    """Goal-conditioned tabular Q-Learning policy executing primitive warehouse actions."""

    def __init__(
        self,
        learning_rate=0.2,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.02,
        seed=None,
    ):
        self.lr = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.actions = list(Action)
        self.q_table = {}
        self.random = random.Random(seed)

    @staticmethod
    def extract_low_level_state(state, subgoal, max_battery=100):
        """Goal-conditioned local state: (subgoal, position, local_4_blocked_mask, needs_charge_here)."""
        x, y = state.robot_position
        grid = state.grid
        h, w = grid.shape
        blocked_mask = 0
        other_robots = set(getattr(state, "other_robots", ()))
        for bit, (dx, dy) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                blocked_mask |= 1 << bit
            elif int(grid[ny, nx]) in (1, 4, 6, 7) or (nx, ny) in other_robots:
                blocked_mask |= 1 << bit

        needs_charge_here = (
            Subgoal(subgoal) == Subgoal.CHARGE_BATTERY
            and tuple(state.robot_position) == tuple(state.charging_station)
            and int(state.battery_level) < int(max_battery)
        )
        return (int(Subgoal(subgoal)), (x, y), blocked_mask, needs_charge_here)

    def _ensure_values(self, ll_state):
        if ll_state not in self.q_table:
            self.q_table[ll_state] = np.zeros(len(self.actions), dtype=float)
        return self.q_table[ll_state]

    def get_q_values(self, state, subgoal, max_battery=100):
        ll_state = self.extract_low_level_state(state, subgoal, max_battery=max_battery)
        values = self.q_table.get(ll_state)
        if values is None:
            return np.zeros(len(self.actions), dtype=float)
        return np.asarray(values, dtype=float).copy()

    def choose_action(self, state, subgoal, max_battery=100, training=True):
        """Select a primitive action conditioned on the current subgoal."""
        if training and self.random.random() < self.epsilon:
            return self.random.choice(self.actions)

        values = self.get_q_values(state, subgoal, max_battery=max_battery)
        best = np.flatnonzero(values == np.max(values))
        return self.actions[int(self.random.choice(best.tolist()))]

    def update(
        self,
        state,
        subgoal,
        action,
        intrinsic_reward,
        next_state,
        subgoal_done,
        max_battery=100,
    ):
        """Goal-conditioned Q-Learning update using intrinsic subgoal reward."""
        action = Action(action)
        s_key = self.extract_low_level_state(state, subgoal, max_battery=max_battery)
        current = self._ensure_values(s_key)
        idx = int(action)

        target = float(intrinsic_reward)
        if not subgoal_done and next_state is not None:
            ns_key = self.extract_low_level_state(next_state, subgoal, max_battery=max_battery)
            next_vals = self._ensure_values(ns_key)
            target += self.gamma * float(np.max(next_vals))

        current[idx] += self.lr * (target - current[idx])

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon
