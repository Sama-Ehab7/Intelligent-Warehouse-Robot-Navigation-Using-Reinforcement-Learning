
from environment.actions import Action

from environment.config import (
    GOAL_REWARD,
    STEP_PENALTY,
    OBSTACLE_PENALTY,
    BOUNDARY_PENALTY,
    WAIT_PENALTY,
    RECHARGE_REWARD
)


def calculate_reward(
    current_position,
    next_position,
    action,
    goal_position,
    grid
):
    """
    Calculate the reward after the robot performs an action.
    """

    action = Action(action)

    # Reaching the goal
    if next_position == goal_position:
        return GOAL_REWARD

    # Waiting
    if action == Action.WAIT:
        return WAIT_PENALTY

    # Recharge
    if action == Action.RECHARGE:
        return RECHARGE_REWARD

    # The robot did not move
    if next_position == current_position:

        x, y = current_position

        dx, dy = {
            Action.UP: (0, -1),
            Action.DOWN: (0, 1),
            Action.LEFT: (-1, 0),
            Action.RIGHT: (1, 0),
        }[action]

        attempted_position = (x + dx, y + dy)

        # Boundary collision
        if not grid.is_inside(attempted_position):
            return BOUNDARY_PENALTY

        # Obstacle or shelf collision
        if grid.is_blocked(attempted_position):
            return OBSTACLE_PENALTY

    # Normal movement
    return STEP_PENALTY
