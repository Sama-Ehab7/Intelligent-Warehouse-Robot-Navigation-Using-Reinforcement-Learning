
from dataclasses import dataclass, field
from typing import Tuple, FrozenSet
import numpy as np


@dataclass
class WarehouseState:
    """
    Represents the current state of the warehouse robot.
    """

    robot_position: Tuple[int, int]
    goal_position: Tuple[int, int]
    grid: np.ndarray

    # Dynamic information (Person 2). Default values keep the
    # original WarehouseState(robot, goal, grid) call working.
    battery_level: int = 100
    moving_obstacles: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)
    temporary_blockages: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)
    charging_station: Tuple[int, int] = (0, 1)

    # Multi-agent preparation: cells used by the OTHER robots
    other_robots: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)

    def __post_init__(self):
        """Validate the state data after initialization."""

        # Make sure positions are tuples and sets are hashable
        self.robot_position = tuple(self.robot_position)
        self.goal_position = tuple(self.goal_position)
        self.charging_station = tuple(self.charging_station)
        self.moving_obstacles = frozenset(map(tuple, self.moving_obstacles))
        self.temporary_blockages = frozenset(map(tuple, self.temporary_blockages))
        self.other_robots = frozenset(map(tuple, self.other_robots))

        if len(self.robot_position) != 2:
            raise ValueError("Robot position must contain (x, y).")

        if len(self.goal_position) != 2:
            raise ValueError("Goal position must contain (x, y).")

        if self.grid.ndim != 2:
            raise ValueError("Grid must be a 2D array.")

        if not self._is_inside(self.robot_position):
            raise ValueError("Robot position is outside the grid.")

        if not self._is_inside(self.goal_position):
            raise ValueError("Goal position is outside the grid.")

        if self.battery_level < 0:
            raise ValueError("Battery level cannot be negative.")

    def _is_inside(self, position):
        """Check whether a position is inside the grid."""

        x, y = position
        height, width = self.grid.shape

        return 0 <= x < width and 0 <= y < height

    def is_goal_reached(self):
        """Check whether the robot has reached the goal."""

        return self.robot_position == self.goal_position

    def get_robot_position(self):
        return self.robot_position

    def get_goal_position(self):
        return self.goal_position

    def get_grid(self):
        return self.grid.copy()

    
    def get_robot_positions(self):
        """This robot first, then the other robots (sorted)."""

        return (self.robot_position,) + tuple(sorted(self.other_robots))

    def to_key(self, battery_bucket_size=1):
        """
        Convert the current state into a hashable key
        for tabular RL algorithms.

        Key = (robot, goal, battery, moving obstacles, temporary blockages)
        When other robots exist, their cells are added as a 6th element.

        battery_bucket_size > 1 groups battery levels (for example 10 means
        0-9, 10-19, ...) to keep the Q-table smaller.
        The charging station never moves, so it is not part of the key.
        """

        battery = int(self.battery_level) // max(1, int(battery_bucket_size))

        key = (
            self.robot_position,
            self.goal_position,
            battery,
            tuple(sorted(self.moving_obstacles)),
            tuple(sorted(self.temporary_blockages))
        )

        if self.other_robots:
            key = key + (tuple(sorted(self.other_robots)),)

        return key
