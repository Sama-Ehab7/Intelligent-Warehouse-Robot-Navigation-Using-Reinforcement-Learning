
from enum import IntEnum


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    WAIT = 4
    RECHARGE = 5


# Movement offsets: (x, y)
ACTION_DELTAS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
    Action.WAIT: (0, 0),
    Action.RECHARGE: (0, 0),
}


def get_action_delta(action):
    """
    Return the movement offset associated with an action.
    """

    try:
        action = Action(action)
    except ValueError:
        raise ValueError(f"Invalid action: {action}")

    return ACTION_DELTAS[action]


def get_all_actions():
    """Return all available action IDs."""

    return list(Action)


def get_action_count():
    """Return the total number of available actions."""

    return len(Action)
