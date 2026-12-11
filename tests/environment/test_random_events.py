import pytest
from environment.random_events import TemporaryBlockageManager
from environment.warehouse_env import WarehouseEnv
from environment.actions import Action

CELLS = [(x, 0) for x in range(5)]


def test_blockage_appears_with_probability_one():
    m = TemporaryBlockageManager(duration=3, probability=1.0, eligible_positions=CELLS, seed=1)
    m.update(occupied_positions=[])
    assert len(m.get_positions()) == 1


def test_no_blockage_with_probability_zero():
    m = TemporaryBlockageManager(duration=3, probability=0.0, eligible_positions=CELLS)
    for _ in range(50): m.update([])
    assert not m.get_positions()


def test_blockage_lasts_exact_duration_then_expires():
    m = TemporaryBlockageManager(duration=3, probability=1.0, eligible_positions=[(0, 0)])
    m.update([]); cell = (0, 0)
    assert m.is_blocked(cell)                    # state after creation step = 1st active state
    m.probability = 0.0
    m.update([]); assert m.is_blocked(cell)      # 2nd
    m.update([]); assert m.is_blocked(cell)      # 3rd
    m.update([]); assert not m.is_blocked(cell)  # reopened


def test_blockages_never_on_prohibited_cells():
    prohibited = {(0, 0), (1, 0), (2, 0)}
    m = TemporaryBlockageManager(duration=2, probability=1.0, eligible_positions=CELLS, seed=3)
    for _ in range(100):
        m.update(occupied_positions={(0, 0), (1, 0)}, moving_obstacles={(2, 0)})
        assert not (m.get_positions() & prohibited)


def test_invalid_arguments():
    with pytest.raises(ValueError): TemporaryBlockageManager(duration=0)
    with pytest.raises(ValueError): TemporaryBlockageManager(probability=1.5)


def test_env_blockages_avoid_all_protected_cells():
    env = WarehouseEnv(seed=5); env.blockage_manager.probability = 1.0
    env.reset()
    protected = (env.grid.obstacles | env.grid.shelves |
                 {env.goal_position, env.start_position, env.charging_station.position})
    for _ in range(150):
        if env.done: env.reset()
        env.step(Action.WAIT)
        blocked = env.blockage_manager.get_positions()
        assert not (blocked & protected)
        assert env.robot_position not in blocked
        assert not (blocked & env.moving_obstacles.get_positions())


def test_robot_cannot_enter_blocked_cell_and_state_shows_it():
    env = WarehouseEnv(enable_dynamics=False); env.reset()
    env.blockage_manager.blockages[(1, 0)] = 5
    assert (1, 0) in env._get_state().temporary_blockages
    assert env._get_state().grid[0, 1] == 7
    next_state, reward, _, info = env.step(Action.RIGHT)
    assert next_state.robot_position == (0, 0)
    assert reward == -10 and info['collision'] == 'blockage'
