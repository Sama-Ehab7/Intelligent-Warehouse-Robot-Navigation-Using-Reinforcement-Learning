"""Subgoal (Option) definitions for Hierarchical Reinforcement Learning (Bonus Challenge 5)."""

from __future__ import annotations

from enum import IntEnum


class Subgoal(IntEnum):
    """High-level options selected by the High-Level Meta-Controller."""

    CHARGE_BATTERY = 0
    NAVIGATE_MID_AISLE = 1
    NAVIGATE_LOWER_GATE = 2
    DELIVER_TO_GOAL = 3


# Walkable strategic corridor gateways in the 12x12 warehouse layout.
MID_AISLE_WAYPOINT = (2, 5)
LOWER_GATE_WAYPOINT = (5, 8)


def get_subgoal_target(subgoal: Subgoal, state) -> tuple[int, int]:
    """Return the (x, y) target coordinates associated with a subgoal."""
    subgoal = Subgoal(subgoal)
    if subgoal == Subgoal.CHARGE_BATTERY:
        return tuple(state.charging_station)
    if subgoal == Subgoal.NAVIGATE_MID_AISLE:
        return MID_AISLE_WAYPOINT
    if subgoal == Subgoal.NAVIGATE_LOWER_GATE:
        return LOWER_GATE_WAYPOINT
    return tuple(state.goal_position)


def is_subgoal_achieved(subgoal: Subgoal, state, max_battery: int = 100) -> bool:
    """Return True when the active subgoal's termination condition is satisfied."""
    subgoal = Subgoal(subgoal)
    if subgoal == Subgoal.CHARGE_BATTERY:
        return (
            tuple(state.robot_position) == tuple(state.charging_station)
            and int(state.battery_level) >= int(max_battery)
        )
    return tuple(state.robot_position) == get_subgoal_target(subgoal, state)


def compute_intrinsic_reward(
    subgoal: Subgoal,
    prev_state,
    action,
    next_state,
    achieved: bool,
    collision: bool,
    max_battery: int = 100,
) -> float:
    """Intrinsic shaping reward guiding the Low-Level Agent toward the active subgoal."""
    subgoal = Subgoal(subgoal)
    if achieved:
        return 30.0

    if collision:
        return -10.0

    # Reward recharging when the active subgoal is CHARGE_BATTERY.
    if subgoal == Subgoal.CHARGE_BATTERY and int(action) == 5:
        if (
            tuple(prev_state.robot_position) == tuple(prev_state.charging_station)
            and int(next_state.battery_level) > int(prev_state.battery_level)
        ):
            return 20.0
        return -6.0

    if int(action) == 4:  # WAIT
        return -2.0
    if int(action) == 5:  # Unneeded RECHARGE during navigation subgoals
        return -6.0

    target = get_subgoal_target(subgoal, next_state)
    prev_dist = abs(prev_state.robot_position[0] - target[0]) + abs(prev_state.robot_position[1] - target[1])
    next_dist = abs(next_state.robot_position[0] - target[0]) + abs(next_state.robot_position[1] - target[1])

    reward = -1.0
    if next_dist < prev_dist:
        reward += 2.0
    elif next_dist > prev_dist:
        reward -= 2.0
    return reward
