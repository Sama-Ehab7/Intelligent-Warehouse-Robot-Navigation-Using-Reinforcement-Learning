# Bonus 2 — Adaptive Multi-Agent Reinforcement Learning

## Architecture
- **`agents/multi_agent/multi_agent_env.py` (`MultiAgentWarehouseEnv`):** Shared 12×12 warehouse supporting $\ge 2$ autonomous robots (`robot_0`: `(0,0)→(11,11)`, `robot_1`: `(11,0)→(0,11)` with intersecting routes), individual batteries/positions/goals, shared moving obstacles, shared temporary blockages, and simultaneous conflict resolution via `environment.transition.resolve_robot_moves()` (prevents same-cell overlap and head-on swaps).
- **`agents/multi_agent/shared_rewards.py`:** Individual movement/collision/battery rewards plus cooperative team completion bonus (`+50` when all robots reach their goals) and safe-yielding bonus (`+2`), or competitive first-to-goal race mode (`+30`/`-10`).
- **`agents/multi_agent/task_allocation.py` (`TaskAllocator`):** Distance-minimizing dynamic goal assignment across available delivery targets.
- **`agents/multi_agent/multi_agent_controller.py` (`MultiAgentController`):** Independent Q-Learning (IQL) where each robot maintains its own peer-aware Q-table keyed by `(position, goal, local_blocked_mask, nearest_peer_relative_direction, battery_tier)`.

## Execution & Verified Results
```powershell
python -m training.train_multi_agent --episodes 1500 --difficulty medium --seed 42 --overwrite
python -m evaluation.evaluate_multi_agent --model models/multi_agent_medium.pkl --difficulty medium --episodes 50 --seed 100 --overwrite
python -m pytest tests/agents/test_multi_agent.py -v
```
Evaluated over 50 Medium episodes (seed 100): **100.0% team success** (`robot_0`: 100%, `robot_1`: 100%), **+343.44** average team reward, **25.48** average steps, **0.00** robot-robot collisions.
