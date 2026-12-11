
import pytest

from environment.grid import WarehouseGrid
from environment.actions import Action
from environment.transition import calculate_next_position


@pytest.fixture
def grid():
    return WarehouseGrid()


def test_move_right(grid):
    result = calculate_next_position((0, 0), Action.RIGHT, grid)
    assert result == (1, 0)


def test_move_down(grid):
    result = calculate_next_position((0, 0), Action.DOWN, grid)
    assert result == (0, 1)


def test_move_outside_grid(grid):
    result = calculate_next_position((0, 0), Action.UP, grid)
    assert result == (0, 0)


def test_move_into_obstacle(grid):
    result = calculate_next_position((0, 2), Action.RIGHT, grid)
    assert result == (0, 2)


def test_wait_action(grid):
    result = calculate_next_position((4, 4), Action.WAIT, grid)
    assert result == (4, 4)


def test_recharge_action(grid):
    result = calculate_next_position((4, 4), Action.RECHARGE, grid)
    assert result == (4, 4)


def test_move_left(grid):
    result = calculate_next_position((2, 0), Action.LEFT, grid)
    assert result == (1, 0)


def test_move_down_to_obstacle(grid):
    result = calculate_next_position((1, 1), Action.DOWN, grid)
    assert result == (1, 1)

    
def test_move_right_multiple_steps(grid):
    position = (0, 0)

    for _ in range(3):
        position = calculate_next_position(position, Action.RIGHT, grid)

    assert position == (3, 0)


def test_invalid_action(grid):
    with pytest.raises(ValueError):
        calculate_next_position((0, 0), 10, grid)
