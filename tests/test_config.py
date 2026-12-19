
from environment.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    GOAL_POSITION,
    MAX_STEPS,
    STATIC_OBSTACLES,
    ACTION_MAPPING,
    GOAL_REWARD,
    STEP_PENALTY,
)


def test_grid_configuration():
    assert GRID_WIDTH == 12
    assert GRID_HEIGHT == 12


def test_start_and_goal_configuration():
    assert START_POSITION == (0, 0)
    assert GOAL_POSITION == (11, 11)


def test_max_steps_configuration():
    assert MAX_STEPS == 200


def test_obstacles_configuration():
    assert len(STATIC_OBSTACLES) == 42
    assert len(set(STATIC_OBSTACLES)) == 42


def test_obstacles_inside_grid():
    for x, y in STATIC_OBSTACLES:
        assert 0 <= x < GRID_WIDTH
        assert 0 <= y < GRID_HEIGHT


def test_obstacles_do_not_overlap_start_or_goal():
    assert START_POSITION not in STATIC_OBSTACLES
    assert GOAL_POSITION not in STATIC_OBSTACLES


def test_action_mapping():
    assert ACTION_MAPPING == {
        "UP": 0,
        "DOWN": 1,
        "LEFT": 2,
        "RIGHT": 3,
        "WAIT": 4,
        "RECHARGE": 5,
    }


def test_reward_configuration():
    assert GOAL_REWARD == 100
    assert STEP_PENALTY == -1
