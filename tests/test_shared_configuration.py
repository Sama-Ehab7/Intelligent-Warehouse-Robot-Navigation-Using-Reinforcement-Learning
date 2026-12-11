
from environment.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    GOAL_POSITION,
    MAX_STEPS,
    STATIC_OBSTACLES
)

from environment.grid import WarehouseGrid
from environment.warehouse_env import WarehouseEnv
from environment.terminal_conditions import MAX_STEPS as TERMINAL_MAX_STEPS


def test_grid_uses_shared_configuration():
    grid = WarehouseGrid()

    assert grid.width == GRID_WIDTH
    assert grid.height == GRID_HEIGHT
    assert grid.start == START_POSITION
    assert grid.goal == GOAL_POSITION
    assert grid.obstacles == set(STATIC_OBSTACLES)


def test_environment_uses_shared_configuration():
    env = WarehouseEnv()

    assert env.grid.width == GRID_WIDTH
    assert env.grid.height == GRID_HEIGHT
    assert env.start_position == START_POSITION
    assert env.goal_position == GOAL_POSITION
    assert env.max_steps == MAX_STEPS


def test_terminal_conditions_use_shared_max_steps():
    assert TERMINAL_MAX_STEPS == MAX_STEPS


def test_environment_supports_custom_configuration():
    env = WarehouseEnv(
        width=12,
        height=12,
        start=(0, 0),
        goal=(11, 11),
        max_steps=100
    )

    assert env.max_steps == 100
    assert env.robot_position == (0, 0)
