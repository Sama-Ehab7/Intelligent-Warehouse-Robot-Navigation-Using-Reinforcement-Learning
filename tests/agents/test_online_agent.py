"""Unit and integration tests for Online Reinforcement Learning (Bonus Challenge 3)."""

import copy
import numpy as np
import pytest

from agents.online import FixedPolicyAgent, OnlineRLAgent
from agents.q_learning import QLearningAgent
from environment.actions import Action
from environment.warehouse_env import WarehouseEnv
from evaluation.evaluate_online import evaluate_online_vs_fixed
from training.train_online import create_shifted_env, run_online_adaptation


def _make_base_agent():
    agent = QLearningAgent(learning_rate=0.2, discount_factor=0.95, epsilon=0.1, min_epsilon=0.01, seed=7)
    env = WarehouseEnv(difficulty="easy", seed=7)
    for _ in range(10):
        s = env.reset()
        done = False
        while not done:
            a = agent.choose_action(s, training=True)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
    return agent


def test_online_agent_preserves_initial_knowledge_and_does_not_mutate_base():
    base = _make_base_agent()
    base_snapshot = copy.deepcopy(base.q_table)
    online = OnlineRLAgent(base, online_learning_rate=0.2, online_epsilon=0.1, seed=5)

    assert online.initial_state_count == len(base_snapshot)
    assert len(online.q_table) == len(base_snapshot)

    env = WarehouseEnv(difficulty="easy", seed=5)
    run_online_adaptation(online, env, episodes=3, seed=5)

    # Online agent actually applied updates and preserved/expanded Q-table.
    assert online.updates_applied > 0
    assert len(online.q_table) >= online.initial_state_count
    assert len(online.adaptation_history) == 3

    # Original base agent was never mutated.
    assert base.q_table.keys() == base_snapshot.keys()
    for key in base_snapshot:
        np.testing.assert_array_equal(base.q_table[key], base_snapshot[key])


def test_fixed_policy_never_updates_q_values():
    base = _make_base_agent()
    fixed = FixedPolicyAgent(base, seed=5)
    before = copy.deepcopy(fixed.q_table)

    env = WarehouseEnv(difficulty="easy", seed=5)
    s = env.reset()
    a = fixed.choose_action(s, training=True)
    ns, r, done, _ = env.step(a)
    delta = fixed.update(s, a, r, ns, done)

    assert delta == 0.0
    assert fixed.updates_applied == 0
    assert fixed.q_table.keys() == before.keys()
    for key in before:
        np.testing.assert_array_equal(fixed.q_table[key], before[key])


def test_env_reset_does_not_reset_online_agent_knowledge():
    base = _make_base_agent()
    online = OnlineRLAgent(base, seed=9)
    env = WarehouseEnv(difficulty="easy", seed=9)
    run_online_adaptation(online, env, episodes=2, seed=9)
    table_size_before_reset = len(online.q_table)
    updates_before_reset = online.updates_applied

    env.reset()
    assert len(online.q_table) == table_size_before_reset
    assert online.updates_applied == updates_before_reset


def test_online_agent_save_and_reload(tmp_path):
    base = _make_base_agent()
    online = OnlineRLAgent(base, seed=3)
    env = create_shifted_env(seed=3)
    run_online_adaptation(online, env, episodes=3, seed=3)

    save_path = tmp_path / "online_agent.pkl"
    online.save(save_path)
    reloaded = OnlineRLAgent.load(save_path)

    assert reloaded.updates_applied == online.updates_applied
    assert len(reloaded.q_table) == len(online.q_table)
    assert len(reloaded.adaptation_history) == len(online.adaptation_history)
    with pytest.raises(FileExistsError):
        online.save(save_path, overwrite=False)


def test_online_vs_fixed_comparison_pipeline(tmp_path):
    base = _make_base_agent()
    csv_out = tmp_path / "online_vs_fixed.csv"
    plot_out = tmp_path / "online_vs_fixed.png"
    report = evaluate_online_vs_fixed(
        base,
        pre_episodes=3,
        post_episodes=10,
        seed=12,
        output_csv=csv_out,
        output_plot=plot_out,
    )
    assert len(report["summary"]) == 2
    assert report["summary"][0]["updates_applied"] > 0
    assert report["summary"][1]["updates_applied"] == 0
    assert csv_out.is_file() and csv_out.stat().st_size > 0
    assert plot_out.is_file() and plot_out.stat().st_size > 0
