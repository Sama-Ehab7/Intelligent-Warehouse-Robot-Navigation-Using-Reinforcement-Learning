
from enum import Enum

from environment.config import MAX_STEPS


class TerminationReason(Enum):
    GOAL_REACHED = "goal_reached"
    MAX_STEPS_REACHED = "max_steps_reached"
    BATTERY_DEPLETED = "battery_depleted"


def check_termination(
    robot_position,
    goal_position,
    step_count,
    max_steps=MAX_STEPS,
    battery_depleted=False
):
    """
    Check whether the current episode should terminate.

    Returns:
        (done, reason)
    """

    # Goal reached
    if robot_position == goal_position:
        return True, TerminationReason.GOAL_REACHED

    # Battery depleted (future integration with Person 2)
    if battery_depleted:
        return True, TerminationReason.BATTERY_DEPLETED

    # Maximum steps reached
    if step_count >= max_steps:
        return True, TerminationReason.MAX_STEPS_REACHED

    return False, None
