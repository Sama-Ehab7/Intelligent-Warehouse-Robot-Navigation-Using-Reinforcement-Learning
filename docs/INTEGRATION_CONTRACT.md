
# Intelligent Warehouse Robot Navigation
## Environment Integration Contract

### 1. Environment Configuration

Grid Width: 12
Grid Height: 12

Start Position: (0, 0)
Goal Position: (11, 11)

Maximum Steps: 200

Layout: Fixed
Static Obstacles: 27

### 2. Environment API

Initialize:

    from environment.warehouse_env import WarehouseEnv

    env = WarehouseEnv()

Reset:

    state = env.reset()

Step:

    next_state, reward, done, info = env.step(action)

The step method returns:
- next_state: WarehouseState object
- reward: Numeric reward
- done: Boolean termination flag
- info: Additional episode information

### 3. State Representation

WarehouseState contains:

- robot_position: (x, y)
- goal_position: (x, y)
- grid: NumPy 2D array

State Key:

    state_key = state.to_key()

Current State Key format:

    (robot_x, robot_y)

Note:
The current key assumes a fixed warehouse layout.
It must be extended when dynamic environment features
such as battery and moving obstacles are introduced.

### 4. Action Space

| Action | ID |
|--------|----|
| UP | 0 |
| DOWN | 1 |
| LEFT | 2 |
| RIGHT | 3 |
| WAIT | 4 |
| RECHARGE | 5 |

All agents must use the same action mapping.

### 5. Reward Function

| Event | Reward |
|-------|--------|
| Goal reached | +100 |
| Normal movement | -1 |
| Obstacle collision | -10 |
| Boundary collision | -10 |
| WAIT | -2 |
| RECHARGE | 0 |

### 6. Transition Rules

- Valid movement updates robot position.
- Movement into obstacles is blocked.
- Movement outside grid boundaries is blocked.
- WAIT keeps the robot in place.
- RECHARGE currently keeps the robot in place.
- Battery recharge behavior will be implemented separately.

### 7. Episode Termination

An episode terminates when:

- Robot reaches the goal.
- Maximum steps are reached.
- Battery depletion is activated by future integration.

### 8. Agent Interface Requirements

Every RL agent must implement:

    choose_action(state)
    get_q_values(state)

Agents must use the shared Action IDs and State representation.

### 9. Compatibility Notes

- Keep the environment API unchanged.
- Do not redefine action IDs.
- Do not duplicate reward constants.
- Import shared configuration from environment.config.
- Dynamic state features must be reflected in the agent state key.
