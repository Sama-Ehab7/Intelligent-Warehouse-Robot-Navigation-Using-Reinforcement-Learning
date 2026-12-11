from environment.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POSITION,
    GOAL_POSITION,
    MAX_STEPS,
    MAX_BATTERY,
    BATTERY_MOVEMENT_COST,
    BATTERY_WAIT_COST,
    CHARGING_STATION_POSITION,
    MOVING_OBSTACLE_PATHS,
    EXTRA_MOVING_OBSTACLE_PATHS,
    TEMP_BLOCKAGE_DURATION,
    TEMP_BLOCKAGE_PROBABILITY,
    WAIT_PENALTY,
    RECHARGE_REWARD,
    INVALID_RECHARGE_PENALTY,
    MOVING_OBSTACLE_PENALTY,
    BLOCKAGE_PENALTY,
    ROBOT_COLLISION_PENALTY,
    BATTERY_DEPLETED_PENALTY
)

from environment.grid import WarehouseGrid
from environment.state import WarehouseState
from environment.actions import Action, get_action_delta
from environment.transition import calculate_next_position
from environment.reward import calculate_reward
from environment.terminal_conditions import (
    check_termination,
    TerminationReason
)

# Person 2: dynamic environment modules
from environment.battery import BatterySystem
from environment.charging_station import ChargingStation
from environment.moving_obstacles import MovingObstacle, MovingObstacleManager
from environment.random_events import TemporaryBlockageManager
from environment.adaptive_difficulty import (
    AdaptiveDifficultyController,
    get_difficulty_settings,
    level_from_name
)


class WarehouseEnv:
    """
    Core environment for Intelligent Warehouse Robot Navigation.

    Person 1: grid, actions, transitions, rewards, termination.
    Person 2: battery, charging station, moving obstacles,
              temporary blockages and adaptive difficulty.

    Order of one step():
        1. Check that the episode is not finished and validate the action.
        2. RECHARGE: recharge if the robot is on the station (it never moves).
           Other actions: move the robot if the target cell is free.
           Static cells, moving obstacles, temporary blockages and
           other robots block the robot (it stays in place).
        3. Consume battery.
        4. Calculate the reward.
        5. Move moving obstacles, then update temporary blockages.
        6. Check terminal conditions (goal > battery depleted > max steps).
        7. Add the battery-depleted penalty if that was the reason.
        8. Return next_state, reward, done, info.

    enable_dynamics=False turns off moving obstacles and temporary
    blockages only (battery and charging stay active).

    difficulty="easy" / "medium" / "hard" fixes the difficulty.
    adaptive_difficulty=True changes it between episodes
    according to the agent's performance.
    """

    def __init__(
        self,
        width=GRID_WIDTH,
        height=GRID_HEIGHT,
        start=START_POSITION,
        goal=GOAL_POSITION,
        max_steps=MAX_STEPS,
        enable_dynamics=True,
        battery=None,
        charging_station=None,
        moving_obstacles=None,
        blockage_manager=None,
        adaptive_difficulty=False,
        difficulty=None,
        difficulty_controller=None,
        seed=None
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
        self.enable_dynamics = enable_dynamics

        # Battery and charging station
        if battery is None:
            battery = BatterySystem(
                MAX_BATTERY,
                BATTERY_MOVEMENT_COST,
                BATTERY_WAIT_COST
            )

        if charging_station is None:
            charging_station = ChargingStation(CHARGING_STATION_POSITION)

        self.battery = battery
        self.charging_station = charging_station

        if not self.grid.is_walkable(self.charging_station.position):
            raise ValueError("Charging station must be on a free cell.")

        # Moving obstacles (None -> default paths from config)
        self.custom_obstacle_paths = moving_obstacles

        if moving_obstacles is None:
            paths = MOVING_OBSTACLE_PATHS
        else:
            paths = moving_obstacles

        self._set_moving_obstacles(paths)

        # Temporary blockages: any free cell except start, goal and station
        eligible_cells = []

        for y in range(height):
            for x in range(width):

                position = (x, y)

                if (
                    self.grid.is_walkable(position)
                    and position != start
                    and position != goal
                    and position != self.charging_station.position
                ):
                    eligible_cells.append(position)

        if blockage_manager is None:
            blockage_manager = TemporaryBlockageManager(
                TEMP_BLOCKAGE_DURATION,
                TEMP_BLOCKAGE_PROBABILITY,
                eligible_cells,
                seed=seed
            )

        self.blockage_manager = blockage_manager

        # Multi-agent preparation: cells used by the other robots
        self.other_robot_positions = set()

        # Adaptive / fixed difficulty
        self.difficulty_controller = difficulty_controller
        self.adaptive_difficulty_enabled = (
            adaptive_difficulty or difficulty_controller is not None
        )

        start_level = None

        if difficulty is not None:
            start_level = level_from_name(difficulty)

        if adaptive_difficulty and self.difficulty_controller is None:

            initial_level = 0 if start_level is None else start_level

            self.difficulty_controller = AdaptiveDifficultyController(
                initial_level=initial_level
            )

        self.current_difficulty = None

        if self.difficulty_controller is not None:
            self._apply_difficulty(self.difficulty_controller.level)

        elif start_level is not None:
            self._apply_difficulty(start_level)

        # Initialize episode variables
        self.robot_position = start
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self.episode_reward = 0.0

    # --------------------------------
    # Dynamic setup helpers (Person 2)
    # --------------------------------

    def _set_moving_obstacles(self, paths):
        """Create the moving obstacles and check their paths."""

        if not self.enable_dynamics:
            self.moving_obstacles = MovingObstacleManager()
            return

        manager = MovingObstacleManager(
            [MovingObstacle(path) for path in paths]
        )

        forbidden_cells = (
            self.grid.obstacles
            | self.grid.shelves
            | {self.start_position, self.goal_position}
        )

        manager.validate(
            forbidden_cells,
            self.grid.width,
            self.grid.height
        )

        self.moving_obstacles = manager

    def _apply_difficulty(self, level):
        """Load the parameters of a difficulty level."""

        settings = get_difficulty_settings(level)

        # Number of moving obstacles
        if self.custom_obstacle_paths is None:

            all_paths = MOVING_OBSTACLE_PATHS + EXTRA_MOVING_OBSTACLE_PATHS
            count = settings["num_moving_obstacles"]

            self._set_moving_obstacles(all_paths[:count])

        # Random events and battery
        self.blockage_manager.probability = settings["blockage_probability"]
        self.blockage_manager.duration = settings["blockage_duration"]
        self.battery.max_battery = settings["max_battery"]

        self.current_difficulty = level_from_name(level)

    def set_difficulty(self, level):
        """
        Fix the difficulty ("easy", "medium", "hard" or 0-2).
        Call it between episodes, then call reset().
        """

        if self.step_count > 0 and not self.done:
            raise RuntimeError(
                "Change the difficulty between episodes, not during one."
            )

        self._apply_difficulty(level_from_name(level))

    def set_other_robot_positions(self, positions):
        """
        Multi-agent hook: tell the environment where the OTHER robots are.

        They block this robot, the moving obstacles and new blockages.
        Call it after reset() and every time the other robots move.
        """

        positions = {tuple(position) for position in positions}

        for position in positions:

            if not self.grid.is_walkable(position):
                raise ValueError(
                    f"Other robot is on a blocked or outside cell: {position}"
                )

            if position == self.robot_position:
                raise ValueError("Two robots cannot occupy the same cell.")

        self.other_robot_positions = positions

    def _get_collision_type(self, position):
        """Return what dynamic object blocks a cell (or None)."""

        if position in self.other_robot_positions:
            return "robot"

        if self.moving_obstacles.is_blocked(position):
            return "moving_obstacle"

        if self.blockage_manager.is_blocked(position):
            return "blockage"

        return None

    # --------------------------------
    # State
    # --------------------------------

    def _get_state(self):
        """
        Create and return the current warehouse state.
        """

        # Copy of the static grid with the dynamic cells added
        grid = self.grid.get_grid()

        station_x, station_y = self.charging_station.position

        if grid[station_y, station_x] == WarehouseGrid.EMPTY:
            grid[station_y, station_x] = WarehouseGrid.CHARGING_STATION

        for x, y in self.moving_obstacles.get_positions():
            grid[y, x] = WarehouseGrid.MOVING_OBSTACLE

        for x, y in self.blockage_manager.get_positions():
            grid[y, x] = WarehouseGrid.TEMP_BLOCKAGE

        return WarehouseState(
            robot_position=self.robot_position,
            goal_position=self.goal_position,
            grid=grid,
            battery_level=self.battery.level,
            moving_obstacles=self.moving_obstacles.get_positions(),
            temporary_blockages=self.blockage_manager.get_positions(),
            charging_station=self.charging_station.position,
            other_robots=frozenset(self.other_robot_positions)
        )

    def reset(self):
        """
        Reset the environment and start a new episode.

        Returns:
            WarehouseState: Initial state.
        """

        # A new difficulty (if any) is applied only between episodes
        if self.difficulty_controller is not None:
            self._apply_difficulty(self.difficulty_controller.level)

        self.robot_position = self.start_position
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self.episode_reward = 0.0

        self.battery.reset()
        self.moving_obstacles.reset()
        self.blockage_manager.reset()
        self.other_robot_positions = set()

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
        collision = None

        # Calculate attempted position
        dx, dy = get_action_delta(action)

        attempted_position = (
            current_position[0] + dx,
            current_position[1] + dy
        )

        if action == Action.RECHARGE:

            # RECHARGE never moves the robot
            if not self.charging_station.is_robot_at_station(current_position):
                reward = INVALID_RECHARGE_PENALTY

            elif self.battery.is_full:
                reward = WAIT_PENALTY

            else:
                self.charging_station.recharge(
                    current_position,
                    self.battery
                )
                reward = RECHARGE_REWARD

        else:

            # Apply transition logic (walls, obstacles, shelves)
            next_position = calculate_next_position(
                current_position,
                action,
                self.grid
            )

            # Moving obstacles, blockages and other robots block the robot
            if next_position != current_position:

                collision = self._get_collision_type(next_position)

                if collision is not None:
                    next_position = current_position

            # Update robot position
            self.robot_position = next_position

            # Update battery
            self.battery.consume(action.name)

            # Calculate reward
            reward = calculate_reward(
                current_position=current_position,
                next_position=next_position,
                action=action,
                goal_position=self.goal_position,
                grid=self.grid
            )

            if collision == "robot":
                reward = ROBOT_COLLISION_PENALTY

            elif collision == "moving_obstacle":
                reward = MOVING_OBSTACLE_PENALTY

            elif collision == "blockage":
                reward = BLOCKAGE_PENALTY

        self.step_count += 1

        # The warehouse changes after the robot acted.
        # Cells used by robots are protected.
        if self.enable_dynamics:

            static_cells = self.grid.obstacles | self.grid.shelves

            self.moving_obstacles.update(
                self.robot_position,
                static_cells,
                self.goal_position,
                extra_blocked=(
                    self.blockage_manager.get_positions()
                    | self.other_robot_positions
                )
            )

            protected_cells = (
                {
                    self.robot_position,
                    self.goal_position,
                    self.start_position,
                    self.charging_station.position
                }
                | self.other_robot_positions
                | static_cells
            )

            self.blockage_manager.update(
                protected_cells,
                self.moving_obstacles.get_positions()
            )

        # Check episode termination
        self.done, self.termination_reason = check_termination(
            robot_position=self.robot_position,
            goal_position=self.goal_position,
            step_count=self.step_count,
            max_steps=self.max_steps,
            battery_depleted=self.battery.is_depleted
        )

        # Battery depletion penalty
        if self.termination_reason == TerminationReason.BATTERY_DEPLETED:
            reward += BATTERY_DEPLETED_PENALTY

        self.episode_reward += reward

        # Adaptive difficulty: record the finished episode
        # (the new level is applied at the next reset)
        controller = self.difficulty_controller

        if self.done and controller is not None:

            reached_goal = (
                self.termination_reason == TerminationReason.GOAL_REACHED
            )

            controller.record_episode(self.episode_reward, reached_goal)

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
            ),

            # Person 2: dynamic information
            "collision": collision,
            "battery_level": self.battery.level,
            "moving_obstacles": sorted(self.moving_obstacles.get_positions()),
            "temporary_blockages": sorted(self.blockage_manager.get_positions()),
            "charging_station": self.charging_station.position,
            "other_robots": sorted(self.other_robot_positions),
            "episode_reward": self.episode_reward,
            "difficulty_level": (
                self.current_difficulty
                if self.current_difficulty is not None
                else 0
            ),
            "next_difficulty_level": (
                controller.level if controller is not None else None
            ),
            "average_reward": (
                controller.average_reward if controller is not None else None
            ),
            "success_rate": (
                controller.success_rate if controller is not None else None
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

        R robot, r other robot, G goal, C charging station,
        M moving obstacle, X temporary blockage,
        S shelf, # obstacle, . free cell
        """

        for y in range(self.grid.height):
            row = []

            for x in range(self.grid.width):

                position = (x, y)

                if position == self.robot_position:
                    row.append("R")

                elif position in self.other_robot_positions:
                    row.append("r")

                elif position == self.goal_position:
                    row.append("G")

                elif position == self.charging_station.position:
                    row.append("C")

                elif position in self.moving_obstacles.get_positions():
                    row.append("M")

                elif position in self.blockage_manager.get_positions():
                    row.append("X")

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
        print(f"Battery: {self.battery.level}/{self.battery.max_battery}")
