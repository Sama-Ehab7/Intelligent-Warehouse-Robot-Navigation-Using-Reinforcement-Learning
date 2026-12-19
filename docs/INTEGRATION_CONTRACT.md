# Intelligent Warehouse Robot Navigation
## Environment Integration Contract

This document records the environment features implemented so far and the interface RL agents should use.

### 1. Shared Configuration

The default warehouse is configured in `environment.config`:

| Setting | Value |
|---|---:|
| Grid width | 12 cells |
| Grid height | 12 cells |
| Start position | `(0, 0)` |
| Goal position | `(11, 11)` |
| Maximum episode steps | 200 |
| Static obstacles | 42 |
| Static shelves | 6 |

Positions use `(x, y)` coordinates, with `x` as the column and `y` as the row. The grid array is indexed as `grid[y, x]`.

`WarehouseEnv` and `WarehouseGrid` accept custom width, height, start, goal, and maximum-step values. The grid also accepts custom obstacle and shelf positions. The default obstacle and shelf layouts come from shared configuration.

### 2. Implemented Environment API

```python
from environment.warehouse_env import WarehouseEnv

env = WarehouseEnv()
state = env.reset()
next_state, reward, done, info = env.step(action)
```

`reset()` starts a new episode and returns its initial `WarehouseState`. `step()` returns:

- `next_state`: the resulting `WarehouseState`
- `reward`: numeric reward for the transition
- `done`: whether the episode has ended
- `info`: step and transition details, including `step_count`, `current_position`, `attempted_position`, `robot_position`, `goal_position`, action name, whether the robot moved, and the termination reason (or `None`)

Stepping after an episode ends raises `RuntimeError`; call `reset()` first. Invalid action IDs raise `ValueError`.

The implementation is split into modules for shared config, actions, state, grid, transitions, rewards, terminal conditions, and the environment (`environment/config.py`, `actions.py`, `state.py`, `grid.py`, `transition.py`, `reward.py`, `terminal_conditions.py`, and `warehouse_env.py`).

### 3. Grid and State

`WarehouseGrid` represents cells with these values:

| Cell | Value |
|---|---:|
| Empty | 0 |
| Obstacle | 1 |
| Start | 2 |
| Goal | 3 |
| Shelf | 4 |

Obstacles and shelves are separate cell types, and both block movement. Grid construction validates dimensions, start and goal positions, obstacle/shelf bounds and overlaps, and verifies that a path exists between start and goal.

`WarehouseState` contains `robot_position`, `goal_position`, and a 2D NumPy grid. Its `get_grid()` method returns a copy. `is_goal_reached()` checks whether the robot is at the goal.

**Update (Phase 2/3):** `to_key()` returns a 6-tuple `(robot, goal, battery, moving obstacles, blockages, moving_obstacle_indices)` (plus a 7th element with `other_robots` when peer robots are present). See `docs/DYNAMIC_ENVIRONMENT_CONTRACT.md`.

### 4. Shared Action IDs

| Action | ID |
|---|---:|
| UP | 0 |
| DOWN | 1 |
| LEFT | 2 |
| RIGHT | 3 |
| WAIT | 4 |
| RECHARGE | 5 |

The IDs are defined by `environment.actions.Action` and mirrored in `environment.config.ACTION_MAPPING`. Agents should use these shared IDs and must not redefine them.

### 5. Implemented Rewards

| Event | Reward |
|---|---:|
| Reach the goal | +100 |
| Valid movement (toward goal / progress) | +1 (`STEP_PENALTY -1 + PROGRESS_REWARD +2`) |
| Valid movement (away from goal / regression) | -3 (`STEP_PENALTY -1 + REGRESSION_PENALTY -2`) |
| Collision with obstacle or shelf | -10 |
| Collision with grid boundary | -10 |
| WAIT | -2 |
| RECHARGE | 0 |

Reward constants are defined in `environment.config` and applied by `environment.reward.calculate_reward`.

### 6. Transition and Episode Rules

- A valid directional move updates the robot position.
- Moves outside the grid or into an obstacle/shelf are blocked; the robot stays in place.
- `WAIT` and `RECHARGE` keep the robot in place.
- Each action increments the episode step count.
- An episode ends when the robot reaches the goal or the maximum step count is reached. Goal completion is checked before the step limit.
- `TerminationReason` also defines `BATTERY_DEPLETED`, and the terminal-condition helper accepts a battery-depleted flag. **Update (Person 2):** battery, charging, moving obstacles, temporary blockages and the battery-depleted termination are now integrated; see `docs/DYNAMIC_ENVIRONMENT_CONTRACT.md` for rewards, step order and terminal priority.

### 7. RL Agent Integration Requirements

Each RL agent should provide:

```python
choose_action(state)
get_q_values(state)
```

Agents must consume the shared `WarehouseState` and action IDs. Keep the environment API and shared reward/action configuration consistent across agents. Extend state representations when new dynamic environment features are implemented.

### 8. Current Verification Coverage

The repository includes tests for configuration, actions, grid construction, state, rewards, transitions, terminal conditions, and the `WarehouseEnv` API, including custom configuration and shared defaults.
