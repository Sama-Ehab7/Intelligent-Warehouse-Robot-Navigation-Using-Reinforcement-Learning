# Bonus 5 — Hierarchical Reinforcement Learning (2-Level Options Framework)

## Architecture
- **`agents/hierarchical/subgoals.py`:** Defines 4 warehouse options (`CHARGE_BATTERY`, `NAVIGATE_MID_AISLE` `(2,5)`, `NAVIGATE_LOWER_GATE` `(5,8)`, `DELIVER_TO_GOAL` `(11,11)`), subgoal completion conditions, and intrinsic rewards.
- **`agents/hierarchical/high_level_agent.py` (`HighLevelAgent`):** Semi-MDP Q-Learning meta-controller over strategic state `(zone, battery_tier, at_charger, near_hazard)` updating $Q_H(s_H, g) \leftarrow Q_H(s_H, g) + \alpha_H [R_{\text{ext}} + \gamma^k \max_{g'} Q_H(s'_H, g') - Q_H(s_H, g)]$ over option duration $k$.
- **`agents/hierarchical/low_level_agent.py` (`LowLevelAgent`):** Goal-conditioned tabular Q-Learning over `(subgoal, position, local_blocked_mask, needs_charge_here)` executing primitive actions `Action(0..5)` using intrinsic subgoal rewards.
- **`agents/hierarchical/hierarchical_agent.py` (`HierarchicalAgent`):** Orchestrates subgoal selection, primitive execution, achievement/timeout (`max_subgoal_steps=30`) switching, status reporting to GUI, and model persistence.

## Execution & Verified Comparison vs. Flat Baselines (50 eps, seed 100)
```powershell
python -m training.train_hierarchical --episodes 1500 --difficulty medium --seed 42 --overwrite
python -m evaluation.evaluate_hierarchical --difficulty medium --episodes 50 --seed 100 --overwrite
python -m evaluation.evaluate_hierarchical --difficulty hard --episodes 50 --seed 100 --overwrite
python -m pytest tests/agents/test_hierarchical_agent.py -v
```

| Agent | Medium Reward | Medium Success | Hard Reward | Hard Success |
|---|---:|---:|---:|---:|
| **Hierarchical RL (2-Level Options)** | **+121.00** | **100.0%** | **+121.00** | **100.0%** |
| Flat Q-Learning | +45.94 | 88.0% | -162.74 | 28.0% |
| Flat SARSA | -23.20 | 72.0% | -113.26 | 42.0% |
| Flat Expected SARSA | -172.86 | 40.0% | -119.50 | 40.0% |
