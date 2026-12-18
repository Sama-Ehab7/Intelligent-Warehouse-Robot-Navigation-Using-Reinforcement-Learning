
"""Ensemble policy combining Q-Learning, SARSA and Expected SARSA."""

import numpy as np

from environment.actions import Action
from agents.ensemble.q_value_averaging import average_q_values


class EnsembleAgent:
    """Greedy policy over the mean Q-values of three required agents."""

    def __init__(self, q_learning_agent, sarsa_agent, expected_sarsa_agent):
        self.agents = {
            "q_learning": q_learning_agent,
            "sarsa": sarsa_agent,
            "expected_sarsa": expected_sarsa_agent,
        }

        missing = [name for name, agent in self.agents.items() if agent is None]
        if missing:
            raise ValueError(
                "Missing required Ensemble agents: " + ", ".join(missing)
            )

        for name, agent in self.agents.items():
            if not callable(getattr(agent, "get_q_values", None)):
                raise TypeError(
                    f"{name} agent must implement get_q_values(state)"
                )

    def get_q_values(self, state):
        return average_q_values(list(self.agents.values()), state)

    def choose_action(self, state, training=False):
        values = self.get_q_values(state)
        # np.argmax makes ties deterministic: lowest shared action ID wins.
        return Action(int(np.argmax(values)))
