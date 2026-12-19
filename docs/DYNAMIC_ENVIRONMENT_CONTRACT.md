# Dynamic Environment Contract (Person 2)

Single source of truth for the dynamic warehouse. Person 3 (RL) and Person 4 (GUI / multi-agent) should read this first.
All values live in `environment/config.py`. Positions are `(x, y)`; the grid is indexed `grid[y, x]`.

## 1. Person 1 core (unchanged)
12x12 grid, start `(0,0)`, goal `(11,11)`, 42 static obstacles (including top/left perimeter barriers), 6 shelves, `MAX_STEPS = 200`.
Actions: UP 0, DOWN 1, LEFT 2, RIGHT 3, WAIT 4, RECHARGE 5 (IDs unchanged).
API: `state = env.reset()`, `next_state, reward, done, info = env.step(action)`. Stepping after `done` raises `RuntimeError`; invalid action IDs raise `ValueError`.

## 2. Step order (one `env.step(action)`)
1. Reject if the episode is finished; validate the action.
2. `RECHARGE`: recharge if on the station, otherwise invalid. The robot never moves on RECHARGE.
   Other actions: move if the target cell is free. Static cells, moving obstacles, temporary blockages and other robots block the robot (it stays in place).
3. Consume battery.
4. Compute the reward.
5. Move moving obstacles, then update temporary blockages (every step, including RECHARGE/WAIT).
6. Check terminal conditions.
7. Add the battery-depleted penalty if that was the reason.
8. Return `(next_state, reward, done, info)`.

## 3. Battery
| Setting | Value |
|---|---|
| `MAX_BATTERY` | 100 (Hard difficulty: 60) |
| `BATTERY_MOVEMENT_COST` | 1 per UP/DOWN/LEFT/RIGHT, **also when the move is blocked** |
| `BATTERY_WAIT_COST` | 1 (WAIT consumes energy) |
| RECHARGE | costs 0 |

Battery is clamped to `[0, max]`. `reset()` refills it. The shortest path is 22 moves, so a full battery is enough for the goal; recharging matters on Hard or after detours.

## 4. Charging station
Position `CHARGING_STATION_POSITION = (0, 1)` (shown as `C` in `render()` and as cell id 5 in `state.grid`).
`RECHARGE` on the station sets the battery to `MAX_BATTERY`. Elsewhere it does nothing and is penalised. The robot never moves on RECHARGE. A moving obstacle may pass over the station; the robot simply cannot enter while it is there.

## 5. Moving obstacles
Predefined cyclic paths (`MOVING_OBSTACLE_PATHS`, plus `EXTRA_MOVING_OBSTACLE_PATHS` used on Hard). Default: one obstacle on `(2,4)->(3,4)->(4,4)->(3,4)->...`.
Each step an obstacle advances one cell **unless** the next cell is a static obstacle/shelf, the goal, a robot, a temporary blockage or another obstacle. In that case it waits. Paths are validated at construction (inside the grid, not on obstacles/shelves/start/goal, distinct start cells). Rendered as `M` / cell id 6.
Robot trying to enter an obstacle cell: robot stays, reward `MOVING_OBSTACLE_PENALTY`, `info['collision'] == 'moving_obstacle'`.

## 6. Temporary blockages
Each step, after expiry, a new blockage appears with probability `TEMP_BLOCKAGE_PROBABILITY` (0.05) on a random eligible cell and lasts `TEMP_BLOCKAGE_DURATION` (5) states (the state returned by the creating step is the first). Never created on: the robot or other robots, the goal, the start, the charging station, static obstacles/shelves, moving obstacles. Rendered `X` / cell id 7. Entering one: robot stays, `BLOCKAGE_PENALTY`, `info['collision'] == 'blockage'`.
`WarehouseEnv(seed=...)` makes the random events reproducible. `enable_dynamics=False` turns off moving obstacles and blockages only (battery and charging remain).

## 7. State (`WarehouseState`)
Fields: `robot_position, goal_position, grid, battery_level, moving_obstacles (frozenset), temporary_blockages (frozenset), charging_station, other_robots (frozenset)`. The first three keep their original meaning; the others have defaults so old constructors still work.
`state.grid` is a copy of the static grid with dynamic cells overlaid: 5 = charging station, 6 = moving obstacle, 7 = temporary blockage (0-4 as before).
`to_key(battery_bucket_size=1)` returns a 6-tuple `(robot, goal, battery, sorted moving obstacles, sorted blockages, moving_obstacle_indices)`; a 7th element with the other robots' cells is appended only when other robots exist.
**Person 1's key `(x, y)` was replaced by this one** (two states with the same position but different battery/obstacles are now different). The Q-table gets large; use `battery_bucket_size=10` (or similar) if training is slow. The old `models/q_learning.pkl` was trained on the old key and should be retrained.

## 8. Rewards
| Event | Reward | Source |
|---|---:|---|
| Reach goal | +100 | P1 `GOAL_REWARD` |
| Valid move (toward goal / Manhattan progress) | +1 (`STEP_PENALTY -1 + PROGRESS_REWARD +2`) | `reward.py` |
| Valid move (away from goal / Manhattan regression) | -3 (`STEP_PENALTY -1 + REGRESSION_PENALTY -2`) | `reward.py` |
| Hit static obstacle/shelf | -10 | P1 `OBSTACLE_PENALTY` |
| Hit grid boundary | -10 | P1 `BOUNDARY_PENALTY` |
| WAIT | -2 | P1 `WAIT_PENALTY` |
| RECHARGE on station, battery not full | 0 | P1 `RECHARGE_REWARD` |
| RECHARGE on station, battery already full | -2 | `WAIT_PENALTY` |
| RECHARGE away from station | -5 | `INVALID_RECHARGE_PENALTY` (new; was 0 before) |
| Hit moving obstacle | -10 | `MOVING_OBSTACLE_PENALTY` |
| Hit temporary blockage | -10 | `BLOCKAGE_PENALTY` |
| Hit another robot | -10 | `ROBOT_COLLISION_PENALTY` |
| Battery depleted before goal | -50 (added to that step's reward) | `BATTERY_DEPLETED_PENALTY` |

## 9. Terminal conditions
Checked in this priority: `goal_reached` > `battery_depleted` > `max_steps_reached`. So if the robot reaches the goal with the last unit of battery, it counts as **goal reached** (no depletion penalty). `info['termination_reason']` holds the string (or `None`). Reaching 0 battery ends the episode immediately, even on the charging station. After `done`, `step()` raises `RuntimeError` until `reset()`.

## 10. `info` dictionary
Original keys (`step_count, current_position, attempted_position, robot_position, goal_position, action, moved, termination_reason`) plus: `collision` (`None|'moving_obstacle'|'blockage'|'robot'`), `battery_level, moving_obstacles, temporary_blockages, charging_station, other_robots, episode_reward, difficulty_level, next_difficulty_level, average_reward, success_rate`.

## 11. Adaptive difficulty (Bonus 4)
Levels: 0 Easy, 1 Medium, 2 Hard (`DIFFICULTY_LEVELS`):
| Level | Moving obstacles | Blockage prob. | Blockage duration | Max battery |
|---|---:|---:|---:|---:|
| Easy | 0 | 0.02 | 3 | 100 |
| Medium (= default env) | 1 | 0.05 | 5 | 100 |
| Hard | 3 | 0.10 | 7 | 60 |

Rule (`environment/adaptive_difficulty.py`), evaluated only when `ADAPTIVE_WINDOW_SIZE = 20` completed episodes are in the window:
* **up** if success rate >= 0.80 **and** average reward >= 20
* **down** if success rate < 0.40 **or** average reward < -100
* otherwise unchanged

After a change the window is emptied, so each level is judged on its own episodes. The level is applied at the next `reset()`, never during an episode.
Usage:
```python
env = WarehouseEnv(difficulty="hard")          # fixed difficulty (fair comparisons)
env = WarehouseEnv(adaptive_difficulty=True)   # starts on Easy and adapts
env.set_difficulty("easy"); env.reset()        # switch manually between episodes
env.difficulty_controller.success_rate / .average_reward / .level_name
```
Without `difficulty` / `adaptive_difficulty` the environment behaves like Medium (config defaults).

## 12. For Person 3 (RL training)
* Use `state.to_key()` (optionally `battery_bucket_size`). Agents already work with it (`QLearningAgent` was smoke-tested).
* For comparisons between algorithms use fixed difficulty and a fixed `seed`.
* Evaluate with `env.difficulty_controller` statistics if you use adaptive mode; train with `adaptive_difficulty=True` for curriculum-style learning.
* Rewards are in section 8; do not hard-code them.

## 13. For Person 4 (multi-agent + GUI) — what exists and what is still to do
Prepared (single-robot behaviour unchanged):
* `env.set_other_robot_positions(cells)`: the other robots' cells block this robot, moving obstacles and new blockages, show up in `state.other_robots`, `info['other_robots']`, `to_key()` and `render()` (`r`). Call it after `reset()` and every time the other robot moves. It raises `ValueError` if a cell is a wall or the robot's own cell. `reset()` clears it.
* `environment.transition.resolve_robot_moves(current_positions, proposed_positions)`: pure helper that stops two robots from entering the same cell or swapping cells.
Not done (Person 4 / Person 3): a real two-robot `step()` (one environment holding two batteries/positions), per-robot rewards, two-agent training. Simplest route: one `WarehouseEnv` per robot, sharing the obstacle layout, and exchanging positions with `set_other_robot_positions` + `resolve_robot_moves` each turn. The two robots also need different start/goal cells (pass `start=`/`goal=`).
GUI: read everything from `state` / `info` (`state.grid` already contains the dynamic cell ids; colours for 5, 6, 7 are still to choose). `main.py` (Person 1's static grid plot) does not show dynamic cells; `env.render()` prints a text view.

## 14. Notes about the repository
* `tests/__init__.py` was added: without it `tests/environment/` shadowed the real `environment` package and **no test could be collected**.
* The empty `environment/dynamics/*.py` placeholders were left untouched; the dynamic code lives in the top-level `environment/` modules (`battery.py, charging_station.py, moving_obstacles.py, random_events.py, adaptive_difficulty.py`).
