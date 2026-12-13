import numpy as np
import pytest

from agents.ensemble import EnsembleAgent, average_q_values
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.actions import Action
from environment.state import WarehouseState


class FixedAgent:
    actions = list(Action)

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def get_q_values(self, state):
        return self.values.copy()


def test_q_value_average_and_action_selection():
    agents = [FixedAgent([1, 0, 0, 0, 0, 0]),
              FixedAgent([0, 2, 0, 0, 0, 0]),
              FixedAgent([0, 0, 3, 0, 0, 0])]
    np.testing.assert_allclose(average_q_values(agents, object()), [1/3, 2/3, 1, 0, 0, 0])
    ensemble = EnsembleAgent(*agents)
    assert ensemble.choose_action(object()) == Action.LEFT


def test_ties_resolve_to_lowest_action_id():
    ensemble = EnsembleAgent(*(FixedAgent(np.zeros(len(Action))) for _ in range(3)))
    assert ensemble.choose_action(None) == Action.UP


def test_missing_agents_and_invalid_vectors_fail_explicitly():
    with pytest.raises(ValueError, match="Missing required"):
        EnsembleAgent(FixedAgent(np.zeros(6)), None, FixedAgent(np.zeros(6)))
    with pytest.raises(ValueError, match="invalid Q-values"):
        average_q_values([FixedAgent(np.zeros(5))], None)
    with pytest.raises(ValueError, match="requires every agent"):
        average_q_values([FixedAgent(np.zeros(6)), None], None)


def test_incompatible_action_ordering_rejected():
    agent = FixedAgent(np.zeros(6))
    agent.actions = list(reversed(Action))
    with pytest.raises(ValueError, match="action ordering"):
        average_q_values([agent], None)


def test_existing_q_learning_and_sarsa_integrate_with_expected_sarsa_contract():
    state = WarehouseState((0, 0), (11, 11), np.zeros((12, 12), dtype=int))
    q_learning = QLearningAgent(epsilon=0)
    sarsa = SARSAAgent(epsilon=0, min_epsilon=0, seed=1)
    expected_sarsa = FixedAgent([0, 0, 0, 0, 0, 8])
    ensemble = EnsembleAgent(q_learning, sarsa, expected_sarsa)
    assert ensemble.get_q_values(state).shape == (len(Action),)
    assert ensemble.choose_action(state) == Action.RECHARGE
