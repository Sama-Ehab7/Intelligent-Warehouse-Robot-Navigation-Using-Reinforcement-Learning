
import numpy as np
import pytest

from environment.state import WarehouseState


def create_state():
    grid = np.zeros((12, 12), dtype=int)

    return WarehouseState(
        robot_position=(0, 0),
        goal_position=(11, 11),
        grid=grid
    )


def test_state_creation():
    state = create_state()

    assert state.robot_position == (0, 0)
    assert state.goal_position == (11, 11)


def test_robot_position():
    state = create_state()

    assert state.get_robot_position() == (0, 0)


def test_goal_position():
    state = create_state()

    assert state.get_goal_position() == (11, 11)


def test_goal_not_reached():
    state = create_state()

    assert state.is_goal_reached() is False


def test_goal_reached():
    grid = np.zeros((12, 12), dtype=int)

    state = WarehouseState(
        robot_position=(11, 11),
        goal_position=(11, 11),
        grid=grid
    )

    assert state.is_goal_reached() is True


def test_invalid_robot_position():
    grid = np.zeros((12, 12), dtype=int)

    with pytest.raises(ValueError):
        WarehouseState(
            robot_position=(15, 0),
            goal_position=(11, 11),
            grid=grid
        )


def test_invalid_grid_dimensions():
    grid = np.zeros((12, 12, 3))

    with pytest.raises(ValueError):
        WarehouseState(
            robot_position=(0, 0),
            goal_position=(11, 11),
            grid=grid
        )


def test_get_grid_returns_copy():
    state = create_state()

    copied_grid = state.get_grid()
    copied_grid[0, 0] = 99

    assert state.grid[0, 0] == 0



def test_state_to_key():
    state = create_state()

    # Includes goal, battery, moving obstacles, blockages, and moving obstacle indices.
    assert state.to_key() == ((0, 0), (11, 11), 100, (), (), ())


def test_state_key_is_hashable():
    state = create_state()

    state_key = state.to_key()

    assert isinstance(hash(state_key), int)


def test_different_positions_have_different_keys():
    grid = np.zeros((12, 12), dtype=int)

    state1 = WarehouseState(
        robot_position=(0, 0),
        goal_position=(11, 11),
        grid=grid
    )

    state2 = WarehouseState(
        robot_position=(1, 0),
        goal_position=(11, 11),
        grid=grid
    )

    assert state1.to_key() != state2.to_key()
