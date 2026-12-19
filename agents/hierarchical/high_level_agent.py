"""High-Level SMDP Meta-Controller selecting warehouse subgoals (Bonus Challenge 5)."""

from __future__ import annotations

import random

import numpy as np

from agents.hierarchical.subgoals import Subgoal


class HighLevelAgent:
    """High-level RL meta-controller using Semi-MDP Q-Learning over subgoals."""

    def __init__(
        self,
        learning_rate=0.15,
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
        self.subgoals = list(Subgoal)
        self.q_table = {}
        self.random = random.Random(seed)
        self.selection_counts = {sg.name: 0 for sg in self.subgoals}

    @staticmethod
    def extract_high_level_state(state, max_battery=100):
        """Build abstract strategic state for high-level decision-making."""
        x, y = state.robot_position
        if y < 5:
            zone = 0  # Upper warehouse (near start & charging station)
        elif y < 8:
            zone = 1  # Middle warehouse (between upper wall and lower gate)
        else:
            zone = 2  # Lower warehouse (delivery zone)

        ratio = float(state.battery_level) / max(1.0, float(max_battery))
        if ratio <= 0.35:
            battery_tier = 0  # Low / critical
        elif ratio <= 0.70:
            battery_tier = 1  # Medium
        else:
            battery_tier = 2  # High

        at_charger = tuple(state.robot_position) == tuple(state.charging_station)
        hazards = set(state.moving_obstacles) | set(state.temporary_blockages)
        near_hazard = any(
            abs(hx - x) + abs(hy - y) <= 2 for hx, hy in hazards
        )
        return (zone, battery_tier, at_charger, near_hazard)

    def _ensure_values(self, hl_state):
        if hl_state not in self.q_table:
            self.q_table[hl_state] = np.zeros(len(self.subgoals), dtype=float)
        return self.q_table[hl_state]

    def get_q_values(self, state, max_battery=100):
        hl_state = self.extract_high_level_state(state, max_battery=max_battery)
        values = self.q_table.get(hl_state)
        if values is None:
            return np.zeros(len(self.subgoals), dtype=float)
        return np.asarray(values, dtype=float).copy()

    def select_subgoal(self, state, max_battery=100, training=True, available_subgoals=None):
        """Select a subgoal via epsilon-greedy over the high-level SMDP Q-values."""
        allowed = list(available_subgoals) if available_subgoals else list(self.subgoals)
        if training and self.random.random() < self.epsilon:
            choice = self.random.choice(allowed)
        else:
            values = self.get_q_values(state, max_battery=max_battery)
            allowed_indices = [int(sg) for sg in allowed]
            allowed_vals = np.array([values[i] for i in allowed_indices], dtype=float)
            best_local = np.flatnonzero(allowed_vals == np.max(allowed_vals))
            chosen_idx = allowed_indices[int(self.random.choice(best_local.tolist()))]
            choice = Subgoal(chosen_idx)

        self.selection_counts[choice.name] = self.selection_counts.get(choice.name, 0) + 1
        return choice

    def update(
        self,
        start_state,
        subgoal,
        accumulated_extrinsic_reward,
        option_steps,
        end_state,
        done,
        max_battery=100,
    ):
        """Apply Semi-MDP Q-Learning update across multi-step option duration k."""
        s_key = self.extract_high_level_state(start_state, max_battery=max_battery)
        current = self._ensure_values(s_key)
        sg_idx = int(Subgoal(subgoal))

        target = float(accumulated_extrinsic_reward)
        if not done and end_state is not None:
            next_key = self.extract_high_level_state(end_state, max_battery=max_battery)
            next_vals = self._ensure_values(next_key)
            target += (self.gamma ** max(1, int(option_steps))) * float(np.max(next_vals))

        current[sg_idx] += self.lr * (target - current[sg_idx])

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon
