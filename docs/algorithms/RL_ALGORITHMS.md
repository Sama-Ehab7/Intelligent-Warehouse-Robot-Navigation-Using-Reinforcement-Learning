
# Reinforcement Learning Algorithms

The warehouse navigation project implements three tabular reinforcement learning algorithms: Q-Learning, SARSA, and Expected SARSA.

All agents share the warehouse environment, state representation, and six-action space.

## 1. Q-Learning

Q-Learning is an off-policy temporal-difference algorithm.

It updates its Q-values using the maximum estimated value of the next state:

Q(s,a) = Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]

The implementation is located in `agents/q_learning.py`.

## 2. SARSA

SARSA is an on-policy temporal-difference algorithm.

It updates its Q-values using the action actually selected in the next state:

Q(s,a) = Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]

The implementation is located in `agents/sarsa.py`.

## 3. Expected SARSA

Expected SARSA is an on-policy temporal-difference algorithm that uses the expected next-state action value under the current policy.

Q(s,a) = Q(s,a) + alpha * [r + gamma * E(Q(s',a')) - Q(s,a)]

The implementation is located in `agents/expected_sarsa.py`.

## 4. Training Configuration

The tuned Hard models were trained using identical configurations:

| Parameter | Value |
|---|---:|
| Episodes | 5,000 |
| Learning rate | 0.1 |
| Discount factor | 0.95 |
| Initial epsilon | 1.0 |
| Epsilon decay | 0.9995 |
| Minimum epsilon | 0.05 |
| Random seed | 42 |
| Difficulty | Hard |

Each trained agent saves its Q-table and training log.

## 5. Model Files

The tuned Hard models are:

- `models/q_learning_hard_tuned.pkl`
- `models/sarsa_hard_tuned.pkl`
- `models/expected_sarsa_hard_tuned.pkl`

Their corresponding training logs are stored in `logs/`.

Only trusted model pickle files should be loaded.

## 6. Evaluation

The agents are evaluated greedily without additional learning.

Evaluation metrics include:

- Average episode reward.
- Success rate.
- Average steps per episode.
- Failure rate.

The evaluation implementation is located in `evaluation/`.
