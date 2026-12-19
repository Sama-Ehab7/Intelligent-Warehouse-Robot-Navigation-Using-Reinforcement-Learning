"""Cooperative and competitive reward functions for Multi-Agent RL (Bonus Challenge 2)."""

from __future__ import annotations

from environment.actions import Action
from environment.config import (
    BATTERY_DEPLETED_PENALTY,
    BLOCKAGE_PENALTY,
    INVALID_RECHARGE_PENALTY,
    MOVING_OBSTACLE_PENALTY,
    RECHARGE_REWARD,
    ROBOT_COLLISION_PENALTY,
    WAIT_PENALTY,
)
from environment.reward import calculate_reward

TEAM_COMPLETION_BONUS = 50.0
COOPERATIVE_YIELD_BONUS = 2.0
COMPETITIVE_WIN_BONUS = 30.0
COMPETITIVE_LOSS_PENALTY = -10.0


def compute_agent_step_reward(
    current_pos,
    next_pos,
    action,
    goal_pos,
    grid,
    collision_type,
    battery_depleted,
    recharged_valid=False,
    recharged_full=False,
    recharged_invalid=False,
    already_at_goal=False,
):
    """Compute individual per-step reward for one robot in the multi-agent warehouse."""
    if already_at_goal:
        return 0.0

    action = Action(action)
    if action == Action.RECHARGE:
        if recharged_invalid:
            reward = float(INVALID_RECHARGE_PENALTY)
        elif recharged_full:
            reward = float(WAIT_PENALTY)
        else:
            reward = float(RECHARGE_REWARD)
    else:
        reward = float(
            calculate_reward(
                current_position=current_pos,
                next_position=next_pos,
                action=action,
                goal_position=goal_pos,
                grid=grid,
            )
        )
        if collision_type == "robot":
            reward = float(ROBOT_COLLISION_PENALTY)
        elif collision_type == "moving_obstacle":
            reward = float(MOVING_OBSTACLE_PENALTY)
        elif collision_type == "blockage":
            reward = float(BLOCKAGE_PENALTY)

    if battery_depleted and next_pos != goal_pos:
        reward += float(BATTERY_DEPLETED_PENALTY)
    return reward


def apply_interaction_rewards(
    base_rewards,
    positions,
    goals,
    collisions,
    mode="cooperative",
    newly_reached=None,
):
    """Add cooperative team bonuses or competitive win/loss shaping."""
    rewards = dict(base_rewards)
    newly_reached = set(newly_reached or ())
    all_reached = all(positions[aid] == goals[aid] for aid in positions)

    if mode == "cooperative":
        if all_reached and newly_reached:
            for aid in rewards:
                rewards[aid] += TEAM_COMPLETION_BONUS

        # Small yield bonus if robots passed within distance 2 without colliding.
        agent_ids = list(positions.keys())
        for i, a1 in enumerate(agent_ids):
            for a2 in agent_ids[i + 1 :]:
                dist = abs(positions[a1][0] - positions[a2][0]) + abs(positions[a1][1] - positions[a2][1])
                if dist <= 2 and collisions.get(a1) != "robot" and collisions.get(a2) != "robot":
                    if positions[a1] != goals[a1]:
                        rewards[a1] += COOPERATIVE_YIELD_BONUS
                    if positions[a2] != goals[a2]:
                        rewards[a2] += COOPERATIVE_YIELD_BONUS

    elif mode == "competitive" and newly_reached:
        for aid in rewards:
            if aid in newly_reached:
                rewards[aid] += COMPETITIVE_WIN_BONUS
            else:
                rewards[aid] += COMPETITIVE_LOSS_PENALTY

    return rewards
