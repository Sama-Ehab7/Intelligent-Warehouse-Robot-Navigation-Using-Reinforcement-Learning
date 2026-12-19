
import pytest

from environment.grid import WarehouseGrid
from environment.actions import Action
from environment.reward import calculate_reward


@pytest.fixture
def grid():
    return WarehouseGrid()


def test_goal_reward(grid):
    reward = calculate_reward(
        (10, 11), (11, 11), Action.RIGHT,
        (11, 11), grid
    )
    assert reward == 100


def test_normal_step_penalty(grid):
    # Moving closer to goal: STEP_PENALTY (-1) + PROGRESS_REWARD (+2) = +1
    progress_reward = calculate_reward(
        (0, 0), (0, 1), Action.DOWN,
        (11, 11), grid
    )
    assert progress_reward == 1

    # Moving away from goal: STEP_PENALTY (-1) + REGRESSION_PENALTY (-2) = -3
    regression_reward = calculate_reward(
        (0, 1), (0, 0), Action.UP,
        (11, 11), grid
    )
    assert regression_reward == -3


def test_obstacle_penalty(grid):
    reward = calculate_reward(
        (0, 0), (0, 0), Action.RIGHT,
        (11, 11), grid
    )
    assert reward == -10


def test_boundary_penalty(grid):
    reward = calculate_reward(
        (0, 0), (0, 0), Action.UP,
        (11, 11), grid
    )
    assert reward == -10


def test_wait_penalty(grid):
    reward = calculate_reward(
        (4, 4), (4, 4), Action.WAIT,
        (11, 11), grid
    )
    assert reward == -2


def test_recharge_reward(grid):
    reward = calculate_reward(
        (4, 4), (4, 4), Action.RECHARGE,
        (11, 11), grid
    )
    assert reward == 0


def test_goal_reward_has_priority(grid):
    reward = calculate_reward(
        (10, 11), (11, 11), Action.RIGHT,
        (11, 11), grid
    )
    assert reward == 100


def test_invalid_action(grid):
    with pytest.raises(ValueError):
        calculate_reward(
            (0, 0), (1, 0), 10,
            (11, 11), grid
        )


def test_shelf_collision_penalty(grid):
    reward = calculate_reward(
        (4, 2),
        (4, 2),
        Action.DOWN,
        (11, 11),
        grid
    )

    assert reward == -10
