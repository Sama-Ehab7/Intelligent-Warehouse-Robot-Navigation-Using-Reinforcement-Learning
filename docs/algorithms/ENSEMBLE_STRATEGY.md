
# Q-Value Averaging Ensemble

## 1. Overview

The project implements a three-agent ensemble combining:

- Q-Learning
- SARSA
- Expected SARSA

The implementation is located in `agents/ensemble/ensemble_agent.py`.

The ensemble combines the estimated action values from all three agents to produce one action-selection policy.

## 2. Aggregation Method

The ensemble uses arithmetic Q-value averaging, not majority voting.

For a given state, each agent provides a Q-value vector. The ensemble calculates the mean value for each action:

Q_ensemble(s,a) = [Q_Q-Learning(s,a) + Q_SARSA(s,a) + Q_ExpectedSARSA(s,a)] / 3

It then selects the action with the highest averaged Q-value:

Action = argmax_a Q_ensemble(s,a)

If multiple actions have the same maximum value, `numpy.argmax` selects the action with the lowest shared action ID.

## 3. Implementation and Validation

The implementation is divided into:

- `agents/ensemble/ensemble_agent.py`: Combines the three agents and selects actions.
- `agents/ensemble/q_value_averaging.py`: Validates and averages their Q-value vectors.

The ensemble requires all three initialized agents.

Validation checks include:

- No required agent is missing.
- Every agent implements `get_q_values(state)`.
- Every returned vector has the expected action-space dimensions.
- All Q-values are finite.
- Agents exposing an action list must follow the shared action ordering.

Invalid or incompatible inputs raise explicit errors.

## 4. Usage

```python
ensemble = EnsembleAgent(
    q_learning_agent,
    sarsa_agent,
    expected_sarsa_agent
)

action = ensemble.choose_action(state)
```

The ensemble uses the agents' existing Q-tables. It does not independently train another Q-table.

## 5. Evaluation Results

The following results were obtained from the project's evaluation experiments.

### Medium difficulty

| Agent | Average Reward | Success Rate | Average Steps |
|---|---:|---:|---:|
| Q-Learning | 45.94 | 88% | 38.10 |
| SARSA | -23.20 | 72% | 54.58 |
| Expected SARSA | -172.86 | 40% | 86.32 |
| Ensemble | 77.34 | 94% | 33.76 |

### Hard difficulty — tuned models

All three individual agents were trained for 5,000 episodes using the same training configuration. Evaluation used 50 episodes with seed 100.

| Agent | Average Reward | Success Rate | Average Steps |
|---|---:|---:|---:|
| Q-Learning | -162.74 | 28% | 60.98 |
| SARSA | -113.26 | 42% | 55.94 |
| Expected SARSA | -119.50 | 40% | 57.16 |
| Ensemble | -18.16 | 68% | 47.72 |

In these experiments, the ensemble achieved the highest success rate and average reward among the evaluated agents.

These results demonstrate promising performance in the tested configurations, but do not establish guaranteed superiority or generalization to all environments and random seeds.

## 6. Limitations

- Ensemble performance depends on the quality of the individual agents.
- Averaging Q-values does not guarantee that the combined policy will outperform every individual agent.
- The agents must use compatible state representations and action ordering.
- The reported results are based on specific evaluation configurations and should be interpreted accordingly.
