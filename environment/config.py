
"""
Shared configuration for the Intelligent Warehouse
Robot Navigation project.
"""

# Warehouse dimensions
GRID_WIDTH = 12
GRID_HEIGHT = 12

# Robot and goal positions: (x, y)
START_POSITION = (0, 0)
GOAL_POSITION = (11, 11)

# Episode settings
MAX_STEPS = 200

# Fixed warehouse layout
STATIC_OBSTACLES = (
    (1, 2), (2, 2), (3, 2),
    (5, 2), (6, 2), (7, 2), (8, 2),

    (3, 5), (4, 5), (5, 5),
    (6, 5), (7, 5), (9, 5), (10, 5),

    (1, 8), (2, 8), (3, 8),
    (4, 8), (6, 8), (7, 8),

    (9, 1), (9, 2), (9, 3),
    (1, 6), (1, 7), (10, 6), (10, 7)
)

# Fixed warehouse shelves: (x, y)
# Shelves are separate from ordinary obstacles,
# but the robot cannot move through them.
STATIC_SHELVES = (
    (4, 3), (5, 3), (6, 3),
    (7, 7), (8, 7), (9, 7)
)

# Action IDs - shared by all RL agents
ACTION_MAPPING = {
    "UP": 0,
    "DOWN": 1,
    "LEFT": 2,
    "RIGHT": 3,
    "WAIT": 4,
    "RECHARGE": 5
}

# Reward configuration
GOAL_REWARD = 100
STEP_PENALTY = -1
OBSTACLE_PENALTY = -10
BOUNDARY_PENALTY = -10
WAIT_PENALTY = -2
RECHARGE_REWARD = 0

# ---------------------------------------------------------------
# Person 2: dynamic environment configuration
# ---------------------------------------------------------------

# Battery
MAX_BATTERY = 100
BATTERY_MOVEMENT_COST = 1      # UP / DOWN / LEFT / RIGHT (even if the move is blocked)
BATTERY_WAIT_COST = 1          # WAIT consumes energy; RECHARGE consumes none

# Charging station (x, y)
CHARGING_STATION_POSITION = (0, 1)

# Moving obstacles: each path is a cycle of cells visited in order.
# The default environment uses MOVING_OBSTACLE_PATHS (1 obstacle).
MOVING_OBSTACLE_PATHS = (((2, 4), (3, 4), (4, 4), (3, 4)),)
# Extra paths that are only used by the Hard difficulty level.
EXTRA_MOVING_OBSTACLE_PATHS = (
    ((8, 4), (7, 4), (6, 4), (7, 4)),
    ((5, 9), (6, 9), (7, 9), (6, 9)),
)

# Temporary blockages
TEMP_BLOCKAGE_DURATION = 5         # steps a blockage stays closed
TEMP_BLOCKAGE_PROBABILITY = 0.05   # chance per step that a new blockage appears

# Extra reward values (Person 2). The Person 1 values above are unchanged.
INVALID_RECHARGE_PENALTY = -5      # RECHARGE while not on the charging station
MOVING_OBSTACLE_PENALTY = -10      # tried to enter a cell held by a moving obstacle
BLOCKAGE_PENALTY = -10             # tried to enter a temporarily blocked cell
ROBOT_COLLISION_PENALTY = -10      # tried to enter a cell held by another robot
BATTERY_DEPLETED_PENALTY = -50     # battery hit 0 before reaching the goal
# RECHARGE at the station with a non-full battery gives RECHARGE_REWARD (0).
# RECHARGE at the station with a FULL battery gives WAIT_PENALTY (useless action).

# ---------------------------------------------------------------
# Bonus 4: adaptive difficulty (levels are 0 = Easy, 1 = Medium, 2 = Hard)
# ---------------------------------------------------------------
DIFFICULTY_NAMES = ("easy", "medium", "hard")
DIFFICULTY_LEVELS = {
    0: {"name": "easy",   "num_moving_obstacles": 0, "blockage_probability": 0.02,
        "blockage_duration": 3, "max_battery": 100},
    1: {"name": "medium", "num_moving_obstacles": 1, "blockage_probability": 0.05,
        "blockage_duration": 5, "max_battery": 100},
    2: {"name": "hard",   "num_moving_obstacles": 3, "blockage_probability": 0.10,
        "blockage_duration": 7, "max_battery": 60},
}
ADAPTIVE_WINDOW_SIZE = 20          # completed episodes evaluated before a decision
ADAPTIVE_SUCCESS_UP = 0.80         # success rate needed to go up
ADAPTIVE_SUCCESS_DOWN = 0.40       # success rate below which we go down
ADAPTIVE_REWARD_UP = 20.0          # average reward also needed to go up
ADAPTIVE_REWARD_DOWN = -100.0      # average reward below which we go down
