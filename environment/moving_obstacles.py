class MovingObstacle:
    """
    A moving obstacle that follows a predefined cyclic path.
    """

    def __init__(self, path):

        if not path:
            raise ValueError("Obstacle path cannot be empty.")

        self.path = [tuple(cell) for cell in path]
        self.index = 0

    @property
    def position(self):
        """Current obstacle position."""

        return self.path[self.index]

    @property
    def next_position(self):
        """The cell the obstacle wants to enter next."""

        return self.path[(self.index + 1) % len(self.path)]

    def reset(self):
        self.index = 0

    def move(self):
        """Move to the next cell of the path."""

        self.index = (self.index + 1) % len(self.path)

        return self.position


class MovingObstacleManager:
    """
    Manages all moving obstacles in the warehouse.
    """

    def __init__(self, obstacles=None):
        self.obstacles = list(obstacles or [])

    def validate(self, forbidden_cells, width=None, height=None):
        """
        Check that every path cell is inside the grid, is not a forbidden
        cell (static obstacles, shelves, start, goal) and that obstacles
        start in different cells. Raises ValueError otherwise.
        """

        forbidden = set(map(tuple, forbidden_cells))

        for obstacle in self.obstacles:

            for x, y in obstacle.path:

                if width is not None and not (0 <= x < width and 0 <= y < height):
                    raise ValueError(
                        f"Moving obstacle path leaves the grid: {(x, y)}"
                    )

                if (x, y) in forbidden:
                    raise ValueError(
                        f"Moving obstacle path overlaps a blocked cell: {(x, y)}"
                    )

        start_cells = [obstacle.path[0] for obstacle in self.obstacles]

        if len(start_cells) != len(set(start_cells)):
            raise ValueError("Moving obstacles must start in different cells.")

    def reset(self):
        for obstacle in self.obstacles:
            obstacle.reset()

    def get_positions(self):
        """Return the set of cells occupied by moving obstacles."""

        return {obstacle.position for obstacle in self.obstacles}

    def is_blocked(self, position):
        return tuple(position) in self.get_positions()

    def update(
        self,
        robot_position,
        static_blocked=(),
        goal_position=None,
        extra_blocked=()
    ):
        """
        Move every obstacle one step along its path.

        An obstacle waits (does not move) when its next cell is a static
        obstacle or shelf, the goal, the robot, a temporary blockage
        (extra_blocked) or a cell used by another moving obstacle.
        Obstacles are handled one by one, so two obstacles can never
        end up in the same cell.
        """

        blocked = set(map(tuple, static_blocked))
        blocked |= set(map(tuple, extra_blocked))
        blocked.add(tuple(robot_position))

        if goal_position is not None:
            blocked.add(tuple(goal_position))

        for obstacle in self.obstacles:

            next_cell = obstacle.next_position

            other_cells = {
                other.position
                for other in self.obstacles
                if other is not obstacle
            }

            if next_cell not in blocked and next_cell not in other_cells:
                obstacle.move()
