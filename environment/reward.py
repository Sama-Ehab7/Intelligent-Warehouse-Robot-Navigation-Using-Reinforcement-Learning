
from environment.actions import Action

from environment.config import (
    GOAL_REWARD,
    STEP_PENALTY,
    OBSTACLE_PENALTY,
    BOUNDARY_PENALTY,
    WAIT_PENALTY,
    RECHARGE_REWARD
)


# Distance-based reward shaping
PROGRESS_REWARD = 2
REGRESSION_PENALTY = -2


def calculate_reward(
    current_position,
    next_position,
    action,
    goal_position,
    grid
):
    """
    Calculate reward based on movement, progress, and goal achievement.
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

    # Robot did not move
    if next_position == current_position:

        x, y = current_position

        dx, dy = {
            Action.UP: (0, -1),
            Action.DOWN: (0, 1),
            Action.LEFT: (-1, 0),
            Action.RIGHT: (1, 0),
        }[action]

        attempted_position = (x + dx, y + dy)

        if not grid.is_inside(attempted_position):
            return BOUNDARY_PENALTY

        if grid.is_blocked(attempted_position):
            return OBSTACLE_PENALTY

        return STEP_PENALTY

    # Manhattan distance before and after movement
    current_distance = (
        abs(current_position[0] - goal_position[0])
        + abs(current_position[1] - goal_position[1])
    )

    next_distance = (
        abs(next_position[0] - goal_position[0])
        + abs(next_position[1] - goal_position[1])
    )

    reward = STEP_PENALTY

    if next_distance < current_distance:
        reward += PROGRESS_REWARD

    elif next_distance > current_distance:
        reward += REGRESSION_PENALTY

    return reward
