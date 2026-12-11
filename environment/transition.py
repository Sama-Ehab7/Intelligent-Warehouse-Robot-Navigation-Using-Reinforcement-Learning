
from environment.actions import Action, get_action_delta


def calculate_next_position(current_position, action, grid):
    """
    Calculate the robot's next position after performing an action.

    The robot cannot move outside the grid or into obstacles.
    WAIT and RECHARGE keep the robot in its current position.
    """

    x, y = current_position

    dx, dy = get_action_delta(action)

    new_position = (x + dx, y + dy)

    # WAIT or RECHARGE
    if action in (Action.WAIT, Action.RECHARGE):
        return current_position

    # Check grid boundaries and obstacles
    if not grid.is_walkable(new_position):
        return current_position

    return new_position
