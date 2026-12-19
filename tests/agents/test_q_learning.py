"""Unit tests for the tabular Q-Learning agent."""

import numpy as np
import pytest

from agents.q_learning import QLearningAgent
from environment.actions import Action
from environment.state import WarehouseState
from training.train_q_learning import train_q_learning


def _state(x=0, y=0):
    return WarehouseState((x, y), (11, 11), np.zeros((12, 12), dtype=int))


def test_q_learning_init_and_invalid_hyperparameters():
    agent = QLearningAgent(learning_rate=0.2, discount_factor=0.9, epsilon=0.5, min_epsilon=0.05, seed=7)
    assert agent.lr == pytest.approx(0.2)
    assert agent.gamma == pytest.approx(0.9)
    assert len(agent.actions) == len(Action)
    with pytest.raises(ValueError):
        QLearningAgent(learning_rate=1.5)
    with pytest.raises(ValueError):
        QLearningAgent(epsilon=0.1, min_epsilon=0.2)


def test_q_learning_off_policy_update_and_terminal_update():
    agent = QLearningAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0, min_epsilon=0.0, seed=1)
    s0, s1 = _state(0, 0), _state(0, 1)
    agent.q_table[s0.to_key()] = np.zeros(len(Action), dtype=float)
    agent.q_table[s1.to_key()] = np.array([1.0, 2.0, 3.0, 10.0, 4.0, 5.0], dtype=float)

    agent.update(s0, Action.DOWN, reward=2.0, next_state=s1, done=False)
    # 0 + 0.5 * (2 + 0.9 * max([1,2,3,10,4,5]) - 0) = 0.5 * 11 = 5.5
    assert agent.q_table[s0.to_key()][int(Action.DOWN)] == pytest.approx(5.5)

    agent.update(s0, Action.UP, reward=10.0, next_state=s1, done=True)
    # Terminal update ignores next_state: 0 + 0.5 * (10 - 0) = 5.0
    assert agent.q_table[s0.to_key()][int(Action.UP)] == pytest.approx(5.0)


def test_q_learning_epsilon_decay_and_reproducible_seed():
    a1 = QLearningAgent(epsilon=0.5, epsilon_decay=0.5, min_epsilon=0.2, seed=42)
    a2 = QLearningAgent(epsilon=0.5, epsilon_decay=0.5, min_epsilon=0.2, seed=42)
    s = _state()
    assert [a1.choose_action(s, training=True) for _ in range(10)] == [
        a2.choose_action(s, training=True) for _ in range(10)
    ]
    assert a1.decay_epsilon() == pytest.approx(0.25)
    assert a1.decay_epsilon() == pytest.approx(0.2)


def test_q_learning_save_load_and_training(tmp_path):
    model = tmp_path / "q.pkl"
    log = tmp_path / "q.csv"
    agent, records = train_q_learning(
        episodes=3, seed=11, difficulty="easy", max_steps=10, model_path=model, log_path=log
    )
    assert len(records) == 3
    assert len(agent.q_table) > 0
    loaded = QLearningAgent.load(model)
    assert isinstance(loaded, QLearningAgent)
    assert len(loaded.q_table) == len(agent.q_table)
    with pytest.raises(ValueError):
        QLearningAgent.load(tmp_path / "missing.pkl")
