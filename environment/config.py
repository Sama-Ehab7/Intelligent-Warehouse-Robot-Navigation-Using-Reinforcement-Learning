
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
