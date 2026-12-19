
import pytest

from environment.warehouse_env import WarehouseEnv
from environment.actions import Action
from environment.terminal_conditions import TerminationReason


@pytest.fixture
def env():
    return WarehouseEnv()


def test_environment_creation(env):
    assert env.robot_position == (0, 0)
    assert env.goal_position == (11, 11)
    assert env.step_count == 0
    assert env.done is False


def test_reset(env):
    env.step(Action.RIGHT)
    state = env.reset()

    assert state.robot_position == (0, 0)
    assert env.step_count == 0
    assert env.done is False


def test_reset_returns_valid_state(env):
    state = env.reset()

    assert state.robot_position == (0, 0)
    assert state.goal_position == (11, 11)
    assert state.grid.shape == (12, 12)


def test_step_returns_four_values(env):
    result = env.step(Action.RIGHT)

    assert len(result) == 4


def test_normal_movement(env):
    next_state, reward, done, info = env.step(Action.DOWN)

    assert next_state.robot_position == (0, 1)
    assert reward == 1  # STEP_PENALTY (-1) + PROGRESS_REWARD (+2)
    assert done is False
    assert info["moved"] is True


def test_obstacle_collision(env):
    env.robot_position = (0, 0)

    next_state, reward, done, info = env.step(Action.RIGHT)

    assert next_state.robot_position == (0, 0)
    assert reward == -10
    assert done is False
    assert info["moved"] is False
    assert info["static_collision"] is True


def test_boundary_collision(env):
    next_state, reward, done, info = env.step(Action.UP)

    assert next_state.robot_position == (0, 0)
    assert reward == -10
    assert done is False


def test_wait_action(env):
    next_state, reward, done, info = env.step(Action.WAIT)

    assert next_state.robot_position == (0, 0)
    assert reward == -2


def test_recharge_action(env):
    next_state, reward, done, info = env.step(Action.RECHARGE)

    assert next_state.robot_position == (0, 0)
    # Person 2: RECHARGE away from the charging station is invalid (-5).
    assert reward == -5


def test_goal_reached(env):
    env.robot_position = (10, 11)

    next_state, reward, done, info = env.step(Action.RIGHT)

    assert next_state.robot_position == (11, 11)
    assert reward == 100
    assert done is True
    assert info["termination_reason"] == "goal_reached"


def test_max_steps_termination():
    env = WarehouseEnv(max_steps=2)

    env.step(Action.RIGHT)
    next_state, reward, done, info = env.step(Action.RIGHT)

    assert done is True
    assert info["termination_reason"] == "max_steps_reached"


def test_step_after_episode_ends():
    env = WarehouseEnv(max_steps=1)

    env.step(Action.RIGHT)

    with pytest.raises(RuntimeError):
        env.step(Action.RIGHT)


def test_invalid_action(env):
    with pytest.raises(ValueError):
        env.step(10)


def test_available_actions(env):
    actions = env.get_available_actions()

    assert len(actions) == 6
    assert Action.UP in actions
    assert Action.RECHARGE in actions


def test_step_count(env):
    env.step(Action.RIGHT)
    env.step(Action.DOWN)

    assert env.step_count == 2
