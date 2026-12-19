# Bonus 3 — Online Reinforcement Learning

## Architecture
- **`agents/online/online_agent.py` (`OnlineRLAgent`):** Loads a pre-trained tabular agent (`Q-Learning`, `SARSA`, or `Expected SARSA`) via deep copy so the source `.pkl` is never mutated. Continues learning from live `(s, a, r, s', done)` transitions without restarting training, combining exact Q-table updates (30%), compact generalizing residual Q-table updates `(pos, battery_bucket, local_blocked_mask)` (70%), bounded experience replay (`replay_steps=4`), and automatic exploration boost upon repeated episode failures.
- **`agents/online/fixed_policy_agent.py` (`FixedPolicyAgent`):** Frozen greedy baseline initialized from the exact same pre-trained weights with zero updates.

## Experimental Evaluation (Environmental Shift)
Pre-change: standard Medium warehouse (`20` episodes). Post-change: new static obstacles added directly on the learned corridor `(2, 6)` and `(6, 9)` plus elevated temporary blockage probability `0.07` (`150` episodes).

```powershell
python -m evaluation.evaluate_online --base-model models/q_learning_medium.pkl --pre-episodes 20 --post-episodes 150 --seed 100 --overwrite
python -m pytest tests/agents/test_online_agent.py -v
```

| Agent | Pre-Shift SR | Post Early SR (1–30) | Post Late SR (121–150) | Post Late Avg Reward | TD Updates |
|---|---:|---:|---:|---:|---:|
| **Online RL Agent** | 100.0% | 86.7% | **100.0%** | **+113.17** | 4,938 |
| **Fixed Policy Agent** | 100.0% | 6.7% | 6.7% | -561.70 | 0 |

Outputs saved in `results/online_vs_fixed_comparison.csv` and `results/plots/online_adaptation.png`.
