"""Two-Level Hierarchical RL Agent coordinating High-Level and Low-Level policies (Bonus Challenge 5)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from agents.hierarchical.high_level_agent import HighLevelAgent
from agents.hierarchical.low_level_agent import LowLevelAgent
from agents.hierarchical.subgoals import (
    Subgoal,
    compute_intrinsic_reward,
    is_subgoal_achieved,
)
from environment.actions import Action


class HierarchicalAgent:
    """Two-level Options/Subgoal Hierarchical Reinforcement Learning Agent.

    - High-Level Agent selects a strategic subgoal (e.g., CHARGE_BATTERY,
      NAVIGATE_MID_AISLE, NAVIGATE_LOWER_GATE, DELIVER_TO_GOAL).
    - Low-Level Agent executes primitive warehouse actions (UP..RECHARGE) until
      the subgoal is achieved, times out, or the episode terminates.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        high_level_agent=None,
        low_level_agent=None,
        max_subgoal_steps=30,
        max_battery=100,
        seed=None,
    ):
        self.high_level = high_level_agent or HighLevelAgent(seed=seed)
        self.low_level = low_level_agent or LowLevelAgent(seed=None if seed is None else seed + 17)
        self.max_subgoal_steps = int(max_subgoal_steps)
        self.max_battery = int(max_battery)
        self.actions = list(Action)

        # Runtime option-execution state
        self.current_subgoal = None
        self.subgoal_start_state = None
        self.subgoal_steps = 0
        self.subgoal_extrinsic_return = 0.0
        self.subgoal_events = []

    def reset_episode(self, max_battery=None):
        """Reset active subgoal tracking at the start of an episode (keeps Q-tables)."""
        if max_battery is not None:
            self.max_battery = int(max_battery)
        self.current_subgoal = None
        self.subgoal_start_state = None
        self.subgoal_steps = 0
        self.subgoal_extrinsic_return = 0.0
        self.subgoal_events = []

    def _available_subgoals(self, state):
        """Exclude subgoals already satisfied at the current state so transitions remain meaningful."""
        available = [
            sg for sg in Subgoal if not is_subgoal_achieved(sg, state, max_battery=self.max_battery)
        ]
        return available or [Subgoal.DELIVER_TO_GOAL]

    def ensure_subgoal(self, state, training=False):
        """Ensure an active subgoal is selected; query High-Level Agent when switching."""
        if (
            self.current_subgoal is None
            or is_subgoal_achieved(self.current_subgoal, state, max_battery=self.max_battery)
            or self.subgoal_steps >= self.max_subgoal_steps
        ):
            self.current_subgoal = self.high_level.select_subgoal(
                state,
                max_battery=self.max_battery,
                training=training,
                available_subgoals=self._available_subgoals(state),
            )
            self.subgoal_start_state = state
            self.subgoal_steps = 0
            self.subgoal_extrinsic_return = 0.0
        return self.current_subgoal

    def get_q_values(self, state):
        """Return low-level Q-values for the currently active (or selected) subgoal."""
        subgoal = self.ensure_subgoal(state, training=False)
        return self.low_level.get_q_values(state, subgoal, max_battery=self.max_battery)

    def choose_action(self, state, training=False):
        """Choose primitive action via High-Level subgoal selection + Low-Level execution."""
        subgoal = self.ensure_subgoal(state, training=training)
        return self.low_level.choose_action(
            state, subgoal, max_battery=self.max_battery, training=training
        )

    def observe_transition(self, state, action, reward, next_state, done, info=None, training=True):
        """Process one environment transition, updating Low-Level and (on termination) High-Level."""
        if self.current_subgoal is None:
            self.ensure_subgoal(state, training=training)

        subgoal = self.current_subgoal
        info = info or {}
        collision = bool(info.get("collision")) or bool(info.get("static_collision"))
        achieved = is_subgoal_achieved(subgoal, next_state, max_battery=self.max_battery)

        self.subgoal_extrinsic_return += (self.high_level.gamma ** self.subgoal_steps) * float(reward)
        self.subgoal_steps += 1
        timed_out = (not achieved) and (self.subgoal_steps >= self.max_subgoal_steps)
        subgoal_terminated = achieved or timed_out or bool(done)

        intrinsic_r = compute_intrinsic_reward(
            subgoal=subgoal,
            prev_state=state,
            action=action,
            next_state=next_state,
            achieved=achieved,
            collision=collision,
            max_battery=self.max_battery,
        )

        if training:
            self.low_level.update(
                state=state,
                subgoal=subgoal,
                action=action,
                intrinsic_reward=intrinsic_r,
                next_state=next_state,
                subgoal_done=subgoal_terminated,
                max_battery=self.max_battery,
            )

        event = None
        if subgoal_terminated:
            outcome = "achieved" if achieved else ("timeout" if timed_out else "episode_done")
            if training:
                # Penalize failed subgoal timeouts mildly in SMDP return to discourage unreachable options
                smdp_reward = self.subgoal_extrinsic_return + (-5.0 if timed_out else 0.0)
                self.high_level.update(
                    start_state=self.subgoal_start_state,
                    subgoal=subgoal,
                    accumulated_extrinsic_reward=smdp_reward,
                    option_steps=self.subgoal_steps,
                    end_state=next_state,
                    done=bool(done),
                    max_battery=self.max_battery,
                )
            event = {
                "subgoal": subgoal.name,
                "outcome": outcome,
                "steps": self.subgoal_steps,
                "extrinsic_return": round(self.subgoal_extrinsic_return, 2),
            }
            self.subgoal_events.append(event)
            self.current_subgoal = None
            self.subgoal_start_state = None
            self.subgoal_steps = 0
            self.subgoal_extrinsic_return = 0.0

        return {
            "subgoal": subgoal.name,
            "intrinsic_reward": intrinsic_r,
            "subgoal_terminated": subgoal_terminated,
            "event": event,
        }

    def decay_epsilon(self):
        return (self.high_level.decay_epsilon(), self.low_level.decay_epsilon())

    def get_status(self):
        return {
            "active_subgoal": self.current_subgoal.name if self.current_subgoal is not None else "NONE",
            "subgoal_steps": self.subgoal_steps,
            "completed_subgoals": sum(1 for e in self.subgoal_events if e["outcome"] == "achieved"),
            "subgoal_switches": len(self.subgoal_events),
        }

    def save(self, path, overwrite=False):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if overwrite else "xb"
        payload = {
            "format": "warehouse_hierarchical_rl",
            "version": self.FORMAT_VERSION,
            "max_subgoal_steps": self.max_subgoal_steps,
            "max_battery": self.max_battery,
            "high_level": {
                "lr": self.high_level.lr,
                "gamma": self.high_level.gamma,
                "epsilon": self.high_level.epsilon,
                "epsilon_decay": self.high_level.epsilon_decay,
                "min_epsilon": self.high_level.min_epsilon,
                "q_table": self.high_level.q_table,
                "selection_counts": self.high_level.selection_counts,
                "random_state": self.high_level.random.getstate(),
            },
            "low_level": {
                "lr": self.low_level.lr,
                "gamma": self.low_level.gamma,
                "epsilon": self.low_level.epsilon,
                "epsilon_decay": self.low_level.epsilon_decay,
                "min_epsilon": self.low_level.min_epsilon,
                "q_table": self.low_level.q_table,
                "random_state": self.low_level.random.getstate(),
            },
        }
        with dest.open(mode) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load HierarchicalAgent from {path}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "warehouse_hierarchical_rl":
            raise ValueError(f"Unsupported HierarchicalAgent model file: {path}")

        hl_data = payload["high_level"]
        ll_data = payload["low_level"]

        hl = HighLevelAgent(
            learning_rate=hl_data["lr"],
            discount_factor=hl_data["gamma"],
            epsilon=hl_data["epsilon"],
            epsilon_decay=hl_data["epsilon_decay"],
            min_epsilon=hl_data["min_epsilon"],
        )
        hl.q_table = {k: np.asarray(v, dtype=float).copy() for k, v in hl_data["q_table"].items()}
        hl.selection_counts = dict(hl_data.get("selection_counts", {}))
        hl.random.setstate(hl_data["random_state"])

        ll = LowLevelAgent(
            learning_rate=ll_data["lr"],
            discount_factor=ll_data["gamma"],
            epsilon=ll_data["epsilon"],
            epsilon_decay=ll_data["epsilon_decay"],
            min_epsilon=ll_data["min_epsilon"],
        )
        ll.q_table = {k: np.asarray(v, dtype=float).copy() for k, v in ll_data["q_table"].items()}
        ll.random.setstate(ll_data["random_state"])

        return cls(
            high_level_agent=hl,
            low_level_agent=ll,
            max_subgoal_steps=payload["max_subgoal_steps"],
            max_battery=payload["max_battery"],
        )
