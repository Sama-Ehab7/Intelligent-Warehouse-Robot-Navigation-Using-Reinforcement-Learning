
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

    battery_level: int = 100
    moving_obstacles: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)
    temporary_blockages: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)

    charging_station: Tuple[int, int] = (0, 1)
    other_robots: FrozenSet[Tuple[int, int]] = field(default_factory=frozenset)

    # NEW: Current position in each moving obstacle's cyclic path
    moving_obstacle_indices: Tuple[int, ...] = ()

    def __post_init__(self):
        """Validate and normalize state data."""

        self.robot_position = tuple(self.robot_position)
        self.goal_position = tuple(self.goal_position)
        self.charging_station = tuple(self.charging_station)

        self.moving_obstacles = frozenset(
            map(tuple, self.moving_obstacles)
        )

        self.temporary_blockages = frozenset(
            map(tuple, self.temporary_blockages)
        )

        self.other_robots = frozenset(
            map(tuple, self.other_robots)
        )

        self.moving_obstacle_indices = tuple(
            self.moving_obstacle_indices
        )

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
        return self.robot_position == self.goal_position

    def get_robot_position(self):
        return self.robot_position

    def get_goal_position(self):
        return self.goal_position

    def get_grid(self):
        return self.grid.copy()

    def get_robot_positions(self):
        return (self.robot_position,) + tuple(sorted(self.other_robots))

    def to_key(self, battery_bucket_size=1):
        """
        Convert the state into a hashable Q-table key.

        Includes moving-obstacle path indices so that identical
        obstacle positions with different movement phases are distinct.
        """

        battery = (
            int(self.battery_level)
            // max(1, int(battery_bucket_size))
        )

        key = (
            self.robot_position,
            self.goal_position,
            battery,
            tuple(sorted(self.moving_obstacles)),
            tuple(sorted(self.temporary_blockages)),
            self.moving_obstacle_indices
        )

        if self.other_robots:
            key = key + (tuple(sorted(self.other_robots)),)

        return key
