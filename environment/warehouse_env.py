
from environment.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    GOAL_POSITION,
    MAX_STEPS
)

from environment.grid import WarehouseGrid
from environment.state import WarehouseState
from environment.actions import Action, get_action_delta
from environment.transition import calculate_next_position
from environment.reward import calculate_reward
from environment.terminal_conditions import check_termination


class WarehouseEnv:
    """
    Core environment for Intelligent Warehouse Robot Navigation.
    """

    def __init__(
        self,
        width=GRID_WIDTH,
        height=GRID_HEIGHT,
        start=START_POSITION,
        goal=GOAL_POSITION,
        max_steps=MAX_STEPS
    ):
        # Initialize warehouse grid
        self.grid = WarehouseGrid(
            width=width,
            height=height,
            start=start,
            goal=goal
        )

        self.start_position = start
        self.goal_position = goal
        self.max_steps = max_steps

        # Initialize episode variables
        self.robot_position = start
        self.step_count = 0
        self.done = False
        self.termination_reason = None

    def _get_state(self):
        """
        Create and return the current warehouse state.
        """

        return WarehouseState(
            robot_position=self.robot_position,
            goal_position=self.goal_position,
            grid=self.grid.get_grid()
        )

    def reset(self):
        """
        Reset the environment and start a new episode.

        Returns:
            WarehouseState: Initial state.
        """

        self.robot_position = self.start_position
        self.step_count = 0
        self.done = False
        self.termination_reason = None

        return self._get_state()

    def step(self, action):
        """
        Execute one action in the environment.

        Returns:
            next_state, reward, done, info
        """

        # Prevent actions after episode termination
        if self.done:
            raise RuntimeError(
                "Episode has ended. Call reset() before the next step."
            )

        # Validate action
        try:
            action = Action(action)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid action: {action}")

        current_position = self.robot_position

        # Calculate attempted position
        dx, dy = get_action_delta(action)

        attempted_position = (
            current_position[0] + dx,
            current_position[1] + dy
        )

        # Apply transition logic
        next_position = calculate_next_position(
            current_position,
            action,
            self.grid
        )

        # Update robot position
        self.robot_position = next_position
        self.step_count += 1

        # Calculate reward
        reward = calculate_reward(
            current_position=current_position,
            next_position=next_position,
            action=action,
            goal_position=self.goal_position,
            grid=self.grid
        )

        # Check episode termination
        self.done, self.termination_reason = check_termination(
            robot_position=self.robot_position,
            goal_position=self.goal_position,
            step_count=self.step_count,
            max_steps=self.max_steps
        )

        # Generate next state
        next_state = self._get_state()

        # Additional information
        info = {
            "step_count": self.step_count,
            "current_position": current_position,
            "attempted_position": attempted_position,
            "robot_position": self.robot_position,
            "goal_position": self.goal_position,
            "action": action.name,
            "moved": self.robot_position != current_position,
            "termination_reason": (
                self.termination_reason.value
                if self.termination_reason is not None
                else None
            )
        }

        return next_state, reward, self.done, info

    def get_available_actions(self):
        """
        Return all available action IDs.
        """

        return list(Action)

    
    def render(self):
        """
        Print a text representation of the warehouse.
        """

        for y in range(self.grid.height):
            row = []

            for x in range(self.grid.width):

                position = (x, y)

                if position == self.robot_position:
                    row.append("R")

                elif position == self.goal_position:
                    row.append("G")

                elif self.grid.is_shelf(position):
                    row.append("S")

                elif self.grid.is_obstacle(position):
                    row.append("#")

                else:
                    row.append(".")

            print(" ".join(row))

        print(f"\nSteps: {self.step_count}/{self.max_steps}")
        print(f"Robot: {self.robot_position}")
        print(f"Goal: {self.goal_position}")

