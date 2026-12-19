"""Unit and integration tests for Two-Level Hierarchical RL (Bonus Challenge 5)."""

import numpy as np
import pytest

from agents.hierarchical import (
    HierarchicalAgent,
    HighLevelAgent,
    LowLevelAgent,
    Subgoal,
    get_subgoal_target,
    is_subgoal_achieved,
)
from environment.actions import Action
from environment.warehouse_env import WarehouseEnv
from evaluation.evaluate_hierarchical import evaluate_hierarchical_agent
from training.train_hierarchical import train_hierarchical


def test_subgoal_targets_and_completion_conditions():
    env = WarehouseEnv(difficulty="medium", seed=1)
    s = env.reset()
    assert get_subgoal_target(Subgoal.CHARGE_BATTERY, s) == (0, 1)
    assert get_subgoal_target(Subgoal.DELIVER_TO_GOAL, s) == (11, 11)
    assert not is_subgoal_achieved(Subgoal.DELIVER_TO_GOAL, s, max_battery=100)

    env.robot_position = (0, 1)
    env.battery.level = 50
    assert not is_subgoal_achieved(Subgoal.CHARGE_BATTERY, env._get_state(), max_battery=100)
    env.battery.level = 100
    assert is_subgoal_achieved(Subgoal.CHARGE_BATTERY, env._get_state(), max_battery=100)


def test_high_level_and_low_level_learning_updates():
    env = WarehouseEnv(difficulty="easy", seed=2)
    hl = HighLevelAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0, min_epsilon=0.0, seed=2)
    ll = LowLevelAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0, min_epsilon=0.0, seed=3)

    s0 = env.reset()
    s1, _, _, _ = env.step(Action.DOWN)

    ll.update(s0, Subgoal.NAVIGATE_MID_AISLE, Action.DOWN, intrinsic_reward=2.0, next_state=s1, subgoal_done=False)
    assert ll.get_q_values(s0, Subgoal.NAVIGATE_MID_AISLE)[int(Action.DOWN)] == pytest.approx(1.0)
    # Conditioning on a different subgoal produces an independent Q-entry.
    assert ll.get_q_values(s0, Subgoal.DELIVER_TO_GOAL)[int(Action.DOWN)] == pytest.approx(0.0)

    hl.update(s0, Subgoal.NAVIGATE_MID_AISLE, accumulated_extrinsic_reward=10.0, option_steps=4, end_state=s1, done=False)
    assert hl.get_q_values(s0)[int(Subgoal.NAVIGATE_MID_AISLE)] == pytest.approx(5.0)


def test_subgoal_execution_completion_timeout_and_switching():
    env = WarehouseEnv(difficulty="easy", seed=4)
    agent = HierarchicalAgent(max_subgoal_steps=3, max_battery=100, seed=4)
    state = env.reset()
    agent.reset_episode(max_battery=100)

    # Force a subgoal timeout after 3 steps of WAIT.
    agent.current_subgoal = Subgoal.DELIVER_TO_GOAL
    agent.subgoal_start_state = state
    for step_idx in range(3):
        next_state, reward, done, info = env.step(Action.WAIT)
        result = agent.observe_transition(state, Action.WAIT, reward, next_state, done, info=info, training=True)
        state = next_state
        if step_idx < 2:
            assert not result["subgoal_terminated"]
        else:
            assert result["subgoal_terminated"]
            assert result["event"]["outcome"] == "timeout"
            assert agent.current_subgoal is None

    # Next action triggers High-Level switch to a new subgoal.
    next_sg = agent.ensure_subgoal(state, training=True)
    assert isinstance(next_sg, Subgoal)
    assert agent.get_status()["subgoal_switches"] == 1


def test_charging_subgoal_completion_switches_goal():
    env = WarehouseEnv(enable_dynamics=False, seed=5)
    state = env.reset()
    env.robot_position = (0, 1)
    env.battery.level = 30
    state = env._get_state()

    agent = HierarchicalAgent(max_subgoal_steps=10, max_battery=100, seed=5)
    agent.reset_episode(max_battery=100)
    agent.current_subgoal = Subgoal.CHARGE_BATTERY
    agent.subgoal_start_state = state

    next_state, reward, done, info = env.step(Action.RECHARGE)
    res = agent.observe_transition(state, Action.RECHARGE, reward, next_state, done, info=info, training=True)
    assert res["subgoal_terminated"] is True
    assert res["event"]["outcome"] == "achieved"
    assert next_state.battery_level == 100
    assert agent.current_subgoal is None


def test_hierarchical_train_save_load_and_evaluate(tmp_path):
    model = tmp_path / "hier.pkl"
    log = tmp_path / "hier.csv"
    agent, records = train_hierarchical(
        episodes=25, difficulty="easy", seed=7, model_path=model, log_path=log
    )
    assert len(records) == 25
    assert len(agent.high_level.q_table) > 0
    assert len(agent.low_level.q_table) > 0

    reloaded = HierarchicalAgent.load(model)
    assert len(reloaded.high_level.q_table) == len(agent.high_level.q_table)
    assert len(reloaded.low_level.q_table) == len(agent.low_level.q_table)

    metrics = evaluate_hierarchical_agent(reloaded, WarehouseEnv(difficulty="easy", seed=7), episodes=5, seed=7)
    assert metrics["episodes"] == 5
    assert 0.0 <= metrics["success_rate"] <= 1.0
