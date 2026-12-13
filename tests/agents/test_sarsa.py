import numpy as np
import pytest
from pathlib import Path

from agents.sarsa import SARSAAgent
from environment.actions import Action
from environment.state import WarehouseState


def state(x=0):
    return WarehouseState((x, 0), (11, 11), np.zeros((12, 12), dtype=int))


@pytest.fixture
def temp_dir():
    directory = Path(__file__).parent / "_person3_test_artifacts"
    directory.mkdir()
    try:
        yield directory
    finally:
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()


def test_initialization_action_shape_and_unseen_read_is_non_mutating():
    agent = SARSAAgent(epsilon=0, min_epsilon=0, seed=2)
    assert agent.get_q_values(state()).shape == (len(Action),)
    assert agent.q_table == {}
    assert agent.choose_action(state(), training=False) in list(Action)


def test_sarsa_update_uses_sampled_next_action_and_terminal_reward_only():
    agent = SARSAAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0,
                       min_epsilon=0, seed=1)
    current, following = state(), state(1)
    agent.q_table[current.to_key()] = np.zeros(len(Action))
    agent.q_table[following.to_key()] = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    agent.update(current, Action.RIGHT, 2, following, Action.WAIT, done=False)
    assert agent.q_table[current.to_key()][Action.RIGHT] == pytest.approx(3.25)
    agent.update(current, Action.UP, 7, done=True)
    assert agent.q_table[current.to_key()][Action.UP] == pytest.approx(3.5)


def test_nonterminal_update_requires_next_action():
    with pytest.raises(ValueError):
        SARSAAgent().update(state(), Action.UP, 1, state(1))


def test_epsilon_decay_respects_floor_and_action_ties_are_valid():
    agent = SARSAAgent(epsilon=0.2, epsilon_decay=0.5, min_epsilon=0.1, seed=3)
    assert agent.decay_epsilon() == pytest.approx(0.1)
    assert agent.choose_action(state(), training=False) in list(Action)


def test_save_load_and_existing_file_protection(temp_dir):
    path = temp_dir / "agent.pkl"
    agent = SARSAAgent(epsilon=0.4, seed=9)
    agent.update(state(), Action.RIGHT, 3, done=True)
    agent.save(path)
    loaded = SARSAAgent.load(path)
    assert loaded.epsilon == pytest.approx(0.4)
    np.testing.assert_array_equal(loaded.get_q_values(state()), agent.get_q_values(state()))
    with pytest.raises(FileExistsError):
        agent.save(path)
    with pytest.raises(ValueError, match="Could not load"):
        SARSAAgent.load(temp_dir / "missing.pkl")
