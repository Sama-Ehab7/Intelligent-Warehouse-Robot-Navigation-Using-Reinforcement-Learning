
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


def resolve_robot_moves(current_positions, proposed_positions):
    """
    Multi-agent preparation (pure helper, not used by the single-robot env).

    Given each robot's current cell and the cell it wants to enter (already
    checked against walls/obstacles), return the final positions so that
    robots never share a cell and never swap cells.
    Rule: robots are handled in order; a robot stays put if its target is
    another robot's current cell, a cell already granted to an earlier robot,
    or would be a head-on swap.
    """
    current = [tuple(p) for p in current_positions]
    proposed = [tuple(p) for p in proposed_positions]
    final = list(current)
    granted = set()
    for i, target in enumerate(proposed):
        if target == current[i]:
            granted.add(target)
            continue
        others_now = {current[j] for j in range(len(current)) if j != i}
        swap = any(proposed[j] == current[i] and current[j] == target
                   for j in range(len(current)) if j != i)
        if target in others_now or target in granted or swap:
            granted.add(current[i])
            continue
        final[i] = target
        granted.add(target)
    return final
