"""Terminal conditions, state, reward and integration tests for the dynamic environment."""
import pytest
from collections import deque

from environment.warehouse_env import WarehouseEnv
from environment.actions import Action
from environment.state import WarehouseState
from environment.transition import resolve_robot_moves
from environment import config


def quiet_env(**kw):
    """Dynamic environment with random blockages switched off (deterministic)."""
    env = WarehouseEnv(**kw); env.blockage_manager.probability = 0; env.reset(); return env


def shortest_path_actions(env):
    """BFS over static cells; returns a list of actions from start to goal."""
    moves = {(0, -1): Action.UP, (0, 1): Action.DOWN, (-1, 0): Action.LEFT, (1, 0): Action.RIGHT}
    prev, queue = {env.start_position: None}, deque([env.start_position])
    while queue:
        p = queue.popleft()
        for (dx, dy), a in moves.items():
            n = (p[0] + dx, p[1] + dy)
            if env.grid.is_walkable(n) and n not in prev:
                prev[n] = (p, a); queue.append(n)
    path, p = [], env.goal_position
    while prev[p]: p, a = prev[p]; path.append(a)
    return path[::-1]


# ----- terminal conditions -----
def test_goal_termination_reason():
    env = quiet_env(enable_dynamics=False); env.robot_position = (10, 11)
    _, reward, done, info = env.step(Action.RIGHT)
    assert done and info['termination_reason'] == 'goal_reached' and reward == config.GOAL_REWARD


def test_battery_depletion_terminates_with_penalty():
    env = quiet_env(enable_dynamics=False); env.battery.level = 1
    _, reward, done, info = env.step(Action.DOWN)
    assert done and info['termination_reason'] == 'battery_depleted'
    # Valid progress move (+1) + battery depleted penalty (-50) = -49
    assert reward == (config.STEP_PENALTY + 2) + config.BATTERY_DEPLETED_PENALTY
    assert info['battery_level'] == 0


def test_goal_and_empty_battery_same_step_counts_as_goal():
    env = quiet_env(enable_dynamics=False); env.robot_position = (10, 11); env.battery.level = 1
    _, reward, done, info = env.step(Action.RIGHT)
    assert info['termination_reason'] == 'goal_reached' and reward == config.GOAL_REWARD


def test_max_steps_termination():
    env = quiet_env(max_steps=3)
    for _ in range(3): _, _, done, info = env.step(Action.WAIT)
    assert done and info['termination_reason'] == 'max_steps_reached'


@pytest.mark.parametrize('action', [Action.RIGHT, Action.RECHARGE, Action.WAIT])
def test_no_actions_after_termination_until_reset(action):
    env = quiet_env(enable_dynamics=False); env.battery.level = 1
    env.step(Action.RIGHT)
    with pytest.raises(RuntimeError):
        env.step(action)
    env.reset(); env.step(action)         # works again after reset


def test_reset_restores_everything():
    env = quiet_env(); env.battery.level = 5; env.robot_position = (3, 3)
    env.blockage_manager.blockages[(5, 0)] = 3
    s = env.reset()
    assert s.robot_position == (0, 0) and s.battery_level == 100
    assert not s.temporary_blockages and s.moving_obstacles == frozenset({(2, 4)})
    assert env.step_count == 0 and not env.done and env.termination_reason is None


# ----- state -----
def test_state_key_distinguishes_battery_and_obstacles():
    env = quiet_env(); a = env._get_state()
    env.battery.level = 50; b = env._get_state()
    assert a.to_key() != b.to_key()
    env.battery.level = 100; env.moving_obstacles.obstacles[0].move()
    assert a.to_key() != env._get_state().to_key()
    env.blockage_manager.blockages[(5, 0)] = 2
    assert len(env._get_state().to_key()[4]) == 1


def test_state_key_battery_bucket():
    env = quiet_env(); env.battery.level = 95
    assert env._get_state().to_key(battery_bucket_size=10)[2] == 9
    hash(env._get_state().to_key())


def test_state_contains_required_fields():
    s = quiet_env()._get_state()
    for field in ('robot_position', 'goal_position', 'grid', 'battery_level',
                  'charging_station', 'moving_obstacles', 'temporary_blockages', 'other_robots'):
        assert hasattr(s, field)


def test_original_state_constructor_still_works():
    import numpy as np
    s = WarehouseState((0, 0), (11, 11), np.zeros((12, 12), dtype=int))
    assert s.battery_level == 100 and s.moving_obstacles == frozenset()


# ----- integration -----
def test_robot_reaches_goal_with_dynamics_on():
    env = quiet_env(); plan = shortest_path_actions(env)
    assert len(plan) == 22
    for a in plan:
        for _ in range(3):                           # retry if a moving obstacle is in the way
            _, _, done, info = env.step(a)
            if info['moved'] or done: break
    assert env.done and info['termination_reason'] == 'goal_reached'
    assert env.battery.level > 0


def test_charging_trip_extends_the_episode():
    env = quiet_env(enable_dynamics=False)
    env.robot_position = (0, 1); env.battery.level = 2
    env.step(Action.RECHARGE)
    assert env.battery.level == 100 and not env.done


def test_all_dynamic_features_together_random_episodes():
    env = WarehouseEnv(seed=7); env.blockage_manager.probability = 0.3
    import random; rng = random.Random(0)
    for _ in range(20):
        state = env.reset(); done = False
        while not done:
            prev_battery = env.battery.level
            state, reward, done, info = env.step(rng.choice(list(Action)))
            assert 0 <= state.battery_level <= env.battery.max_battery
            assert state.battery_level <= prev_battery or info['action'] == 'RECHARGE'
            dyn = state.moving_obstacles | state.temporary_blockages
            assert state.robot_position not in dyn
            assert not (state.moving_obstacles & state.temporary_blockages)
            static = env.grid.obstacles | env.grid.shelves
            assert not (dyn & static) and env.goal_position not in dyn
        assert info['termination_reason'] in ('goal_reached', 'battery_depleted', 'max_steps_reached')


def test_original_api_shapes():
    env = WarehouseEnv(); s = env.reset()
    assert isinstance(s, WarehouseState)
    ns, r, d, info = env.step(0)                     # plain int action ids still work
    assert isinstance(ns, WarehouseState) and isinstance(r, (int, float)) and isinstance(d, bool)
    for key in ('step_count', 'current_position', 'attempted_position', 'robot_position',
                'goal_position', 'action', 'moved', 'termination_reason'):
        assert key in info


def test_q_learning_agent_runs_on_new_state():
    from agents.q_learning import QLearningAgent
    env = WarehouseEnv(); agent = QLearningAgent(); s = env.reset()
    for _ in range(5):
        a = agent.choose_action(s); ns, r, d, _ = env.step(a); agent.update(s, a, r, ns, d); s = ns
        if d: break


# ----- multi-agent preparation -----
def test_other_robot_blocks_this_robot():
    env = quiet_env(enable_dynamics=False)
    env.set_other_robot_positions([(0, 1)])
    assert (0, 1) in env._get_state().other_robots and len(env._get_state().to_key()) == 7
    ns, reward, _, info = env.step(Action.DOWN)
    assert ns.robot_position == (0, 0) and info['collision'] == 'robot'
    assert reward == config.ROBOT_COLLISION_PENALTY


def test_other_robot_hooks_validate_input():
    env = quiet_env()
    with pytest.raises(ValueError): env.set_other_robot_positions([(0, 0)])   # same cell
    with pytest.raises(ValueError): env.set_other_robot_positions([(1, 0)])   # obstacle


def test_resolve_robot_moves_prevents_overlap_and_swap():
    assert resolve_robot_moves([(0, 0), (2, 0)], [(1, 0), (1, 0)]) == [(1, 0), (2, 0)]   # same target
    assert resolve_robot_moves([(0, 0), (1, 0)], [(1, 0), (0, 0)]) == [(0, 0), (1, 0)]   # swap
    assert resolve_robot_moves([(0, 0), (3, 0)], [(1, 0), (2, 0)]) == [(1, 0), (2, 0)]   # free moves
