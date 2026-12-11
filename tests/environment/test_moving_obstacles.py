import pytest
from environment.moving_obstacles import MovingObstacle, MovingObstacleManager
from environment.warehouse_env import WarehouseEnv
from environment.actions import Action


def test_obstacle_follows_path_cyclically():
    o = MovingObstacle([(0, 0), (1, 0), (2, 0)])
    assert [o.move() for _ in range(4)] == [(1, 0), (2, 0), (0, 0), (1, 0)]


def test_manager_moves_obstacles():
    m = MovingObstacleManager([MovingObstacle([(0, 0), (1, 0)])])
    m.update(robot_position=(9, 9))
    assert m.get_positions() == {(1, 0)}


def test_obstacle_waits_for_static_cell_goal_robot_and_blockage():
    for kwargs in [dict(robot_position=(1, 0)),
                   dict(robot_position=(9, 9), static_blocked={(1, 0)}),
                   dict(robot_position=(9, 9), goal_position=(1, 0)),
                   dict(robot_position=(9, 9), extra_blocked={(1, 0)})]:
        m = MovingObstacleManager([MovingObstacle([(0, 0), (1, 0)])])
        m.update(**kwargs)
        assert m.get_positions() == {(0, 0)}


def test_obstacles_never_share_a_cell():
    a = MovingObstacle([(0, 0), (1, 0)])
    b = MovingObstacle([(2, 0), (1, 0), (2, 0)])
    m = MovingObstacleManager([a, b])
    for _ in range(10):
        m.update(robot_position=(9, 9))
        assert a.position != b.position


def test_validate_rejects_bad_paths():
    with pytest.raises(ValueError):
        MovingObstacleManager([MovingObstacle([(1, 1), (2, 1)])]).validate({(2, 1)})
    with pytest.raises(ValueError):
        MovingObstacleManager([MovingObstacle([(0, 0), (5, 5)])]).validate(set(), 3, 3)
    with pytest.raises(ValueError):
        MovingObstacleManager([MovingObstacle([(0, 0)]), MovingObstacle([(0, 0)])]).validate(set())


def test_env_rejects_path_through_shelf():
    with pytest.raises(ValueError):
        WarehouseEnv(moving_obstacles=[[(4, 3), (4, 4)]])   # (4, 3) is a shelf


def test_default_obstacles_never_enter_forbidden_cells():
    env = WarehouseEnv(blockage_manager=None); env.reset()
    forbidden = env.grid.obstacles | env.grid.shelves | {env.goal_position}
    for _ in range(40):
        env.step(Action.WAIT) if not env.done else env.reset()
        assert not (env.moving_obstacles.get_positions() & forbidden)


def test_robot_cannot_enter_moving_obstacle_cell():
    env = WarehouseEnv(moving_obstacles=[[(1, 0), (1, 0)]], enable_dynamics=True)
    env.blockage_manager.probability = 0
    env.reset()
    next_state, reward, done, info = env.step(Action.RIGHT)
    assert next_state.robot_position == (0, 0)
    assert reward == -10 and info['collision'] == 'moving_obstacle'


def test_obstacle_does_not_move_onto_robot():
    env = WarehouseEnv(moving_obstacles=[[(2, 0), (1, 0)]])
    env.blockage_manager.probability = 0
    env.reset()
    env.step(Action.RIGHT)                       # robot -> (1, 0); obstacle at (2, 0) wants (1, 0)
    assert env.robot_position == (1, 0)
    assert env.moving_obstacles.get_positions() == {(2, 0)}


def test_state_shows_moving_obstacles():
    env = WarehouseEnv(); s = env.reset()
    assert s.moving_obstacles == frozenset({(2, 4)}) and s.grid[4, 2] == 6
    s2, *_ = env.step(Action.WAIT)
    assert s2.moving_obstacles == frozenset({(3, 4)})
