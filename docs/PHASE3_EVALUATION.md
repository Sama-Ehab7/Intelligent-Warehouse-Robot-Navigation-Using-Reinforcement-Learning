
# Phase 3 — Training, Evaluation and Comparison

## 1. Overview

Phase 3 evaluates the performance of three tabular reinforcement learning algorithms and their combined ensemble policy:

- Q-Learning
- SARSA
- Expected SARSA
- Q-Value Averaging Ensemble

The evaluation process measures how effectively the agents navigate the warehouse environment under different difficulty settings.

## 2. Evaluation Methodology

The individual agents are evaluated using `evaluation/evaluate_agents.py`.

Evaluation is greedy: agents select actions using their learned Q-values without additional learning or epsilon decay.

The evaluation process temporarily preserves and restores the agent's Q-table and exploration settings.

The reported metrics include:

- Average episode reward.
- Success rate.
- Average steps per episode.
- Failure rate.

A successful episode is one that reaches the goal. Other terminal outcomes count as failures.

## 3. Ensemble Evaluation

The ensemble is implemented in `agents/ensemble/ensemble_agent.py`.

It combines the Q-value vectors from Q-Learning, SARSA and Expected SARSA through arithmetic averaging.

The combined policy selects the action with the highest average Q-value.

The ensemble is evaluated through `evaluation/evaluate_ensemble.py`.

## 4. Training Configuration

The tuned Hard models were trained using the following configuration:

| Parameter | Value |
|---|---:|
| Training episodes | 5,000 |
| Learning rate | 0.1 |
| Discount factor | 0.95 |
| Initial epsilon | 1.0 |
| Epsilon decay | 0.9995 |
| Minimum epsilon | 0.05 |
| Random seed | 42 |
| Difficulty | Hard |

The trained models are saved in `models/`, while episode-level training records are saved in `logs/`.

## 5. Hard Difficulty — Tuned Model Results

The following results were obtained by evaluating the trained models over 50 episodes using seed 100.

| Agent | Average Reward | Success Rate | Average Steps |
|---|---:|---:|---:|
| Q-Learning | -162.74 | 28% | 60.98 |
| SARSA | -113.26 | 42% | 55.94 |
| Expected SARSA | -119.50 | 40% | 57.16 |
| Ensemble | -18.16 | 68% | 47.72 |

The ensemble achieved the highest average reward and success rate in this experiment.

These results are specific to the tested configuration and do not establish guaranteed performance across other seeds or environments.

## 6. Medium Difficulty Results

| Agent | Average Reward | Success Rate | Average Steps |
|---|---:|---:|---:|
| Q-Learning | 45.94 | 88% | 38.10 |
| SARSA | -23.20 | 72% | 54.58 |
| Expected SARSA | -172.86 | 40% | 86.32 |
| Ensemble | 77.34 | 94% | 33.76 |

The ensemble also achieved the highest average reward and success rate in the recorded Medium evaluation.

## 7. Learning Curves and Comparison Plots

The implementation is located in `evaluation/learning_curves.py`.

It supports:

- Training reward curves from episode-level CSV logs.
- Average reward comparison.
- Success-rate comparison.

For the tuned Hard experiment, the generated plots are stored in:

`results/plots/hard_tuned/`

The output files are:

- `learning_curves.png`
- `reward_comparison.png`
- `success_rate.png`

The learning curves use a 50-episode rolling mean.

## 8. Convergence Analysis

The implementation is located in `evaluation/convergence_analysis.py`.

It analyzes training logs using 500-episode windows and calculates:

- Final 500-episode average reward.
- Best 500-episode average reward.
- Final 500-episode success rate.
- Reward standard deviation.
- Reward change across the last two 250-episode sections.
- A heuristic possible-plateau indicator.

### Hard Training Convergence Results

| Metric | Q-Learning | SARSA | Expected SARSA |
|---|---:|---:|---:|
| Final 500 average reward | -202.61 | -188.01 | -176.76 |
| Best 500 average reward | -201.65 | -188.01 | -176.07 |
| Final 500 success rate | 15.4% | 19.6% | 22.8% |
| Reward standard deviation | 123.05 | 133.35 | 140.91 |
| Reward change in last 250 comparison | +2.86 | +35.32 | +26.76 |
| Possible plateau | Yes | No | No |

The plateau indicator is heuristic and should not be interpreted as mathematical proof of convergence.

The convergence report is saved at:

`results/hard_tuned_convergence.csv`

## 9. Reproducing the Experiments

### Generate learning curves and comparison plots

```powershell
python -m evaluation.learning_curves --learning-log "Q-Learning=logs/q_learning_hard_tuned.csv" --learning-log "SARSA=logs/sarsa_hard_tuned.csv" --learning-log "Expected SARSA=logs/expected_sarsa_hard_tuned.csv" --comparison-csv results/ensemble_comparison_hard_tuned.csv --output-dir results/plots/hard_tuned
```

### Run convergence analysis

```powershell
python -m evaluation.convergence_analysis --log "Q-Learning=logs/q_learning_hard_tuned.csv" --log "SARSA=logs/sarsa_hard_tuned.csv" --log "Expected SARSA=logs/expected_sarsa_hard_tuned.csv" --output results/hard_tuned_convergence.csv
```

### Evaluate the tuned Hard ensemble

```powershell
python -m evaluation.evaluate_ensemble --difficulty hard --episodes 50 --seed 100 --q-model models/q_learning_hard_tuned.pkl --sarsa-model models/sarsa_hard_tuned.pkl --expected-sarsa-model models/expected_sarsa_hard_tuned.pkl --output results/ensemble_comparison_hard_tuned.csv
```

## 10. Limitations

- Evaluation results depend on the environment configuration and random seed.
- The Hard comparison uses 50 evaluation episodes.
- Training results include exploration, whereas evaluation uses greedy action selection.
- The ensemble's performance depends on the quality and compatibility of its component agents.
- A heuristic plateau indicator does not prove convergence.
- More evaluation seeds and episodes would provide stronger evidence of generalization.
