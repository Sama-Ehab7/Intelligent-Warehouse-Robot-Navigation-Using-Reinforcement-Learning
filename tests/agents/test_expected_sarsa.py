"""Unit tests for the tabular Expected SARSA agent."""

import csv
import numpy as np
import pytest

from agents.expected_sarsa import ExpectedSARSAAgent
from environment.actions import Action
from environment.state import WarehouseState
from training.train_expected_sarsa import train_expected_sarsa


def _state(x=0, y=0):
    return WarehouseState((x, y), (11, 11), np.zeros((12, 12), dtype=int))


def test_expected_sarsa_init_and_non_mutating_read():
    agent = ExpectedSARSAAgent(epsilon=0.2, min_epsilon=0.05, seed=3)
    assert agent.get_q_values(_state()).shape == (len(Action),)
    assert agent.q_table == {}
    with pytest.raises(ValueError):
        ExpectedSARSAAgent(discount_factor=-0.1)


def test_expected_sarsa_expectation_and_update():
    agent = ExpectedSARSAAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.2, min_epsilon=0.01, seed=1)
    s0, s1 = _state(0, 0), _state(0, 1)
    agent.q_table[s0.to_key()] = np.zeros(len(Action), dtype=float)
    agent.q_table[s1.to_key()] = np.array([1.0, 2.0, 3.0, 10.0, 4.0, 5.0], dtype=float)

    expected_v = (0.2 / 6.0) * (1 + 2 + 3 + 10 + 4 + 5) + 0.8 * 10.0
    assert agent.expected_value(s1) == pytest.approx(expected_v)

    agent.update(s0, Action.DOWN, reward=2.0, next_state=s1, done=False)
    assert agent.q_table[s0.to_key()][int(Action.DOWN)] == pytest.approx(0.5 * (2.0 + 0.9 * expected_v))

    agent.update(s0, Action.UP, reward=8.0, next_state=s1, done=True)
    assert agent.q_table[s0.to_key()][int(Action.UP)] == pytest.approx(4.0)


def test_expected_sarsa_save_load_and_training(tmp_path):
    model = tmp_path / "es.pkl"
    log = tmp_path / "es.csv"
    agent, records = train_expected_sarsa(
        episodes=3, seed=13, difficulty="easy", max_steps=10, model_path=model, log_path=log
    )
    assert len(records) == 3
    loaded = ExpectedSARSAAgent.load(model)
    assert isinstance(loaded, ExpectedSARSAAgent)
    assert len(loaded.q_table) == len(agent.q_table)
    with log.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert {"episode", "total_reward", "steps", "success", "battery_level"}.issubset(rows[0])
    with pytest.raises(FileExistsError):
        agent.save(model)
    with pytest.raises(ValueError):
        ExpectedSARSAAgent.load(tmp_path / "does_not_exist.pkl")
