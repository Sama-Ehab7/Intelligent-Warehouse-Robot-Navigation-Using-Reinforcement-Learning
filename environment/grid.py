
import numpy as np
from collections import deque

from environment.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    GOAL_POSITION,
    STATIC_OBSTACLES,
    STATIC_SHELVES
)


class WarehouseGrid:

    # Cell Types
    EMPTY = 0
    OBSTACLE = 1
    START = 2
    GOAL = 3
    SHELF = 4

    # Dynamic cell ids (Person 2).
    # Only used in the grid copy that is stored in the state.
    CHARGING_STATION = 5
    MOVING_OBSTACLE = 6
    TEMP_BLOCKAGE = 7

    def __init__(
        self,
        width=GRID_WIDTH,
        height=GRID_HEIGHT,
        start=START_POSITION,
        goal=GOAL_POSITION,
        obstacles=None,
        shelves=None
    ):

        self.width = width
        self.height = height

        self.start = start
        self.goal = goal

        # Load default obstacles
        if obstacles is None:
            obstacles = STATIC_OBSTACLES

        # Load default shelves
        if shelves is None:
            shelves = STATIC_SHELVES

        self.obstacles = set(obstacles)
        self.shelves = set(shelves)

        # Validate warehouse layout
        self._validate_layout()

        # Create warehouse matrix
        self.grid = np.zeros(
            (self.height, self.width),
            dtype=np.int8
        )

        self._build_grid()

        # Ensure destination is reachable
        if not self.has_valid_path():
            raise ValueError(
                "No valid path exists between Start and Goal."
            )

    # --------------------------------
    # Validate Warehouse Layout
    # --------------------------------

    def _validate_layout(self):

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Grid dimensions must be positive.")

        if not self.is_inside(self.start):
            raise ValueError("Start position is outside the grid.")

        if not self.is_inside(self.goal):
            raise ValueError("Goal position is outside the grid.")

        if self.start == self.goal:
            raise ValueError("Start and Goal must be different.")

        # Validate obstacles
        for position in self.obstacles:

            if not self.is_inside(position):
                raise ValueError(
                    f"Obstacle outside grid: {position}"
                )

            if position == self.start or position == self.goal:
                raise ValueError(
                    f"Obstacle overlaps Start or Goal: {position}"
                )

        # Validate shelves
        for position in self.shelves:

            if not self.is_inside(position):
                raise ValueError(
                    f"Shelf outside grid: {position}"
                )

            if position == self.start or position == self.goal:
                raise ValueError(
                    f"Shelf overlaps Start or Goal: {position}"
                )

            if position in self.obstacles:
                raise ValueError(
                    f"Shelf overlaps an obstacle: {position}"
                )

    # --------------------------------
    # Build Grid
    # --------------------------------

    def _build_grid(self):

        self.grid.fill(self.EMPTY)

        # Add ordinary obstacles
        for x, y in self.obstacles:
            self.grid[y, x] = self.OBSTACLE

        # Add shelves
        for x, y in self.shelves:
            self.grid[y, x] = self.SHELF

        # Add Start and Goal
        sx, sy = self.start
        gx, gy = self.goal

        self.grid[sy, sx] = self.START
        self.grid[gy, gx] = self.GOAL

    # --------------------------------
    # Check Grid Boundaries
    # --------------------------------

    def is_inside(self, position):

        x, y = position

        return (
            0 <= x < self.width
            and 0 <= y < self.height
        )

    # --------------------------------
    # Check Ordinary Obstacles
    # --------------------------------

    def is_obstacle(self, position):

        return position in self.obstacles

    # --------------------------------
    # Check Shelves
    # --------------------------------

    def is_shelf(self, position):

        return position in self.shelves

    # --------------------------------
    # Check Any Blocked Cell
    # --------------------------------

    def is_blocked(self, position):

        return (
            self.is_obstacle(position)
            or self.is_shelf(position)
        )

    # --------------------------------
    # Check Valid Movement Cell
    # --------------------------------

    def is_walkable(self, position):

        return (
            self.is_inside(position)
            and not self.is_blocked(position)
        )

    # --------------------------------
    # Get Cell Type
    # --------------------------------

    def get_cell(self, position):

        if not self.is_inside(position):
            raise ValueError("Position outside grid.")

        x, y = position

        return self.grid[y, x]

    # --------------------------------
    # Get Grid Copy
    # --------------------------------

    def get_grid(self):

        return self.grid.copy()

    # --------------------------------
    # Check If Goal Is Reachable
    # --------------------------------

    def has_valid_path(self):

        queue = deque([self.start])
        visited = {self.start}

        directions = [
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0)
        ]

        while queue:

            x, y = queue.popleft()

            if (x, y) == self.goal:
                return True

            for dx, dy in directions:

                new_position = (
                    x + dx,
                    y + dy
                )

                if (
                    self.is_walkable(new_position)
                    and new_position not in visited
                ):

                    visited.add(new_position)
                    queue.append(new_position)

        return False
