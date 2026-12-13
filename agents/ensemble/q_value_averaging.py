"""Validated Q-value averaging for agents using the shared action space."""

import numpy as np

from environment.actions import Action


def average_q_values(agents, state):
    """Return the arithmetic mean Q-vector; every supplied agent is required."""
    if not agents or any(agent is None for agent in agents):
        raise ValueError("Q-value averaging requires every agent")
    vectors = []
    expected_shape = (len(Action),)
    for agent in agents:
        getter = getattr(agent, "get_q_values", None)
        if not callable(getter):
            raise TypeError(f"{type(agent).__name__} does not implement get_q_values(state)")
        vector = np.asarray(getter(state), dtype=float)
        if vector.shape != expected_shape or not np.all(np.isfinite(vector)):
            raise ValueError(f"{type(agent).__name__} returned invalid Q-values; expected {expected_shape}")
        actions = getattr(agent, "actions", None)
        if actions is not None and list(actions) != list(Action):
            raise ValueError(f"{type(agent).__name__} uses an incompatible action ordering")
        vectors.append(vector)
    return np.mean(np.stack(vectors), axis=0)
