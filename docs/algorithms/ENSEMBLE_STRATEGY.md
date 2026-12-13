# Q-value averaging ensemble

`agents/ensemble/ensemble_agent.py` combines three required agents: the
existing Person 2 `QLearningAgent`, Person 3 `SARSAAgent`, and the Person 4
Expected SARSA agent. It takes their `get_q_values(state)` vectors, validates
the shared six-action ordering and finite values, averages each action value,
then chooses the maximum (ties resolve to the lowest action ID).

Construct it with all three initialized agents:

```python
ensemble = EnsembleAgent(q_learning_agent, sarsa_agent, expected_sarsa_agent)
action = ensemble.choose_action(state)
```

Missing or incompatible agents raise an explicit error. This repository does
not currently contain Expected SARSA, so the real three-agent ensemble cannot
yet be instantiated. No test doubles should be confused with trained models.
