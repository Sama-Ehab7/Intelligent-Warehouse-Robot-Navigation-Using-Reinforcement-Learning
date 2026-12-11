
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class WarehouseState:
    """
    Represents the current state of the warehouse robot.
    """

    robot_position: Tuple[int, int]
    goal_position: Tuple[int, int]
    grid: np.ndarray

    def __post_init__(self):
        """Validate the state data after initialization."""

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

    
    def to_key(self):
        """
        Convert the current state into a hashable key
        for tabular RL algorithms.

        Valid for the current fixed warehouse layout
        and fixed goal configuration.
        """

        x, y = self.robot_position

        return (x, y)

