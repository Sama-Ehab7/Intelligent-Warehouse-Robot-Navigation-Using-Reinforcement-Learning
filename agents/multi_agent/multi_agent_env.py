"""Shared Multi-Agent Warehouse Environment supporting >=2 interacting robots (Bonus Challenge 2)."""

from __future__ import annotations

from agents.multi_agent.shared_rewards import (
    apply_interaction_rewards,
    compute_agent_step_reward,
)
from agents.multi_agent.task_allocation import TaskAllocator
from environment.actions import Action
from environment.adaptive_difficulty import get_difficulty_settings, level_from_name
from environment.battery import BatterySystem
from environment.charging_station import ChargingStation
from environment.config import (
    BATTERY_MOVEMENT_COST,
    BATTERY_WAIT_COST,
    CHARGING_STATION_POSITION,
    EXTRA_MOVING_OBSTACLE_PATHS,
    GRID_HEIGHT,
    GRID_WIDTH,
    MAX_BATTERY,
    MAX_STEPS,
    MOVING_OBSTACLE_PATHS,
    TEMP_BLOCKAGE_DURATION,
    TEMP_BLOCKAGE_PROBABILITY,
)
from environment.grid import WarehouseGrid
from environment.moving_obstacles import MovingObstacle, MovingObstacleManager
from environment.random_events import TemporaryBlockageManager
from environment.state import WarehouseState
from environment.transition import calculate_next_position, resolve_robot_moves


DEFAULT_STARTS = ((0, 0), (11, 0))
DEFAULT_GOALS = ((11, 11), (0, 11))


class MultiAgentWarehouseEnv:
    """Shared 12x12 warehouse with >=2 autonomous robots that move simultaneously.

    Features:
    - Individual robot positions, goals, batteries, and done states.
    - Simultaneous conflict resolution via `environment.transition.resolve_robot_moves`
      (prevents same-cell collisions and head-on cell swaps).
    - Shared moving obstacles, temporary blockages, and charging station.
    - Cooperative (default) or competitive reward modes.
    """

    def __init__(
        self,
        num_agents=2,
        starts=None,
        goals=None,
        mode="cooperative",
        difficulty="medium",
        enable_dynamics=True,
        max_steps=MAX_STEPS,
        use_task_allocator=False,
        seed=None,
    ):
        if num_agents < 2:
            raise ValueError("MultiAgentWarehouseEnv requires at least 2 agents")
        if mode not in ("cooperative", "competitive"):
            raise ValueError("mode must be 'cooperative' or 'competitive'")

        self.num_agents = int(num_agents)
        self.agent_ids = [f"robot_{i}" for i in range(self.num_agents)]
        self.mode = mode
        self.enable_dynamics = bool(enable_dynamics)
        self.max_steps = int(max_steps)
        self.use_task_allocator = bool(use_task_allocator)
        self.difficulty = difficulty

        default_starts = list(DEFAULT_STARTS) + [(11, 2), (0, 2)]
        default_goals = list(DEFAULT_GOALS) + [(5, 11), (8, 11)]
        self.start_positions = {
            aid: tuple((starts or default_starts)[i])
            for i, aid in enumerate(self.agent_ids)
        }
        self.base_goals = [
            tuple((goals or default_goals)[i]) for i in range(self.num_agents)
        ]
        if self.mode == "competitive":
            # In competitive mode, all robots race to the same delivery target.
            shared_goal = self.base_goals[0]
            self.base_goals = [shared_goal for _ in range(self.num_agents)]

        self.grid = WarehouseGrid(
            width=GRID_WIDTH,
            height=GRID_HEIGHT,
            start=self.start_positions["robot_0"],
            goal=self.base_goals[0],
        )
        for aid, pos in self.start_positions.items():
            if not self.grid.is_walkable(pos):
                raise ValueError(f"Start position for {aid} is not walkable: {pos}")
        if len(set(self.start_positions.values())) != self.num_agents:
            raise ValueError("Robots must start on distinct walkable cells")
        for g in self.base_goals:
            if not self.grid.is_walkable(g):
                raise ValueError(f"Goal position is not walkable: {g}")

        self.charging_station = ChargingStation(CHARGING_STATION_POSITION)
        self.task_allocator = TaskAllocator(self.base_goals)

        settings = get_difficulty_settings(level_from_name(difficulty))
        self.max_battery = int(settings["max_battery"])
        self.batteries = {
            aid: BatterySystem(self.max_battery, BATTERY_MOVEMENT_COST, BATTERY_WAIT_COST)
            for aid in self.agent_ids
        }

        if self.enable_dynamics:
            all_paths = MOVING_OBSTACLE_PATHS + EXTRA_MOVING_OBSTACLE_PATHS
            paths = all_paths[: settings["num_moving_obstacles"]]
            self.moving_obstacles = MovingObstacleManager([MovingObstacle(p) for p in paths])
        else:
            self.moving_obstacles = MovingObstacleManager()

        protected_init = (
            set(self.start_positions.values())
            | set(self.base_goals)
            | {self.charging_station.position}
        )
        eligible = [
            (x, y)
            for y in range(self.grid.height)
            for x in range(self.grid.width)
            if self.grid.is_walkable((x, y)) and (x, y) not in protected_init
        ]
        self.blockage_manager = TemporaryBlockageManager(
            duration=settings["blockage_duration"],
            probability=settings["blockage_probability"],
            eligible_positions=eligible,
            seed=seed,
        )

        self.positions = {}
        self.goals = {}
        self.agent_done = {}
        self.episode_rewards = {}
        self.robot_collisions = 0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self.reset()

    def _build_grid_with_dynamics(self):
        grid = self.grid.get_grid()
        sx, sy = self.charging_station.position
        if grid[sy, sx] == WarehouseGrid.EMPTY:
            grid[sy, sx] = WarehouseGrid.CHARGING_STATION
        for x, y in self.moving_obstacles.get_positions():
            grid[y, x] = WarehouseGrid.MOVING_OBSTACLE
        for x, y in self.blockage_manager.get_positions():
            grid[y, x] = WarehouseGrid.TEMP_BLOCKAGE
        return grid

    def _get_observations(self):
        grid = self._build_grid_with_dynamics()
        obs = {}
        moving_pos = self.moving_obstacles.get_positions()
        block_pos = self.blockage_manager.get_positions()
        indices = tuple(o.index for o in self.moving_obstacles.obstacles)

        for aid in self.agent_ids:
            others = frozenset(
                pos for other_id, pos in self.positions.items() if other_id != aid
            )
            obs[aid] = WarehouseState(
                robot_position=self.positions[aid],
                goal_position=self.goals[aid],
                grid=grid.copy(),
                battery_level=self.batteries[aid].level,
                moving_obstacles=moving_pos,
                temporary_blockages=block_pos,
                charging_station=self.charging_station.position,
                other_robots=others,
                moving_obstacle_indices=indices,
            )
        return obs

    def reset(self):
        """Reset all robots, batteries, moving obstacles, blockages, and task assignments."""
        self.positions = dict(self.start_positions)
        if self.use_task_allocator and self.mode == "cooperative":
            self.goals = self.task_allocator.assign(self.positions, self.base_goals)
        else:
            self.goals = {
                aid: self.base_goals[i] for i, aid in enumerate(self.agent_ids)
            }
        for aid in self.agent_ids:
            self.batteries[aid].reset()
        self.moving_obstacles.reset()
        self.blockage_manager.reset()
        self.agent_done = {aid: False for aid in self.agent_ids}
        self.episode_rewards = {aid: 0.0 for aid in self.agent_ids}
        self.robot_collisions = 0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        return self._get_observations()

    def step(self, actions):
        """Execute simultaneous actions for all robots and resolve robot-robot conflicts."""
        if self.done:
            raise RuntimeError("Episode has ended. Call reset() before the next step.")

        if isinstance(actions, (list, tuple)):
            if len(actions) != self.num_agents:
                raise ValueError(f"Expected {self.num_agents} actions, got {len(actions)}")
            action_map = {aid: Action(actions[i]) for i, aid in enumerate(self.agent_ids)}
        elif isinstance(actions, dict):
            action_map = {aid: Action(actions[aid]) for aid in self.agent_ids}
        else:
            raise TypeError("actions must be a dict or sequence of Actions")

        prev_positions = dict(self.positions)
        was_at_goal = {aid: prev_positions[aid] == self.goals[aid] for aid in self.agent_ids}
        proposed = []
        collisions = {aid: None for aid in self.agent_ids}
        recharge_flags = {aid: (False, False, False) for aid in self.agent_ids}

        # Step 1: Validate moves against static grid, moving obstacles, and temporary blockages.
        for aid in self.agent_ids:
            cur = prev_positions[aid]
            act = action_map[aid]

            if was_at_goal[aid] or self.batteries[aid].is_depleted:
                proposed.append(cur)
                continue

            if act == Action.RECHARGE:
                if not self.charging_station.is_robot_at_station(cur):
                    recharge_flags[aid] = (False, False, True)
                elif self.batteries[aid].is_full:
                    recharge_flags[aid] = (False, True, False)
                else:
                    self.charging_station.recharge(cur, self.batteries[aid])
                    recharge_flags[aid] = (True, False, False)
                proposed.append(cur)
                continue

            nxt = calculate_next_position(cur, act, self.grid)
            if nxt != cur:
                if self.moving_obstacles.is_blocked(nxt):
                    collisions[aid] = "moving_obstacle"
                    nxt = cur
                elif self.blockage_manager.is_blocked(nxt):
                    collisions[aid] = "blockage"
                    nxt = cur
            proposed.append(nxt)

        # Step 2: Simultaneous robot-robot conflict & swap resolution.
        current_list = [prev_positions[aid] for aid in self.agent_ids]
        final_list = resolve_robot_moves(current_list, proposed)

        for i, aid in enumerate(self.agent_ids):
            if proposed[i] != current_list[i] and final_list[i] == current_list[i]:
                collisions[aid] = "robot"
                self.robot_collisions += 1
            self.positions[aid] = final_list[i]

        # Step 3: Battery consumption & per-agent base rewards.
        base_rewards = {}
        newly_reached = set()
        for aid in self.agent_ids:
            act = action_map[aid]
            if not was_at_goal[aid] and not self.batteries[aid].is_depleted and act != Action.RECHARGE:
                self.batteries[aid].consume(act.name)

            reached_now = (not was_at_goal[aid]) and (self.positions[aid] == self.goals[aid])
            if reached_now:
                newly_reached.add(aid)

            r_valid, r_full, r_invalid = recharge_flags[aid]
            base_rewards[aid] = compute_agent_step_reward(
                current_pos=prev_positions[aid],
                next_pos=self.positions[aid],
                action=act,
                goal_pos=self.goals[aid],
                grid=self.grid,
                collision_type=collisions[aid],
                battery_depleted=self.batteries[aid].is_depleted,
                recharged_valid=r_valid,
                recharged_full=r_full,
                recharged_invalid=r_invalid,
                already_at_goal=was_at_goal[aid],
            )

        # Step 4: Cooperative / competitive interaction rewards.
        rewards = apply_interaction_rewards(
            base_rewards=base_rewards,
            positions=self.positions,
            goals=self.goals,
            collisions=collisions,
            mode=self.mode,
            newly_reached=newly_reached,
        )
        for aid in self.agent_ids:
            self.episode_rewards[aid] += rewards[aid]

        self.step_count += 1

        # Step 5: Update shared dynamics while protecting all robot cells.
        if self.enable_dynamics:
            static_cells = self.grid.obstacles | self.grid.shelves
            all_robot_cells = set(self.positions.values())
            other_than_0 = all_robot_cells - {self.positions["robot_0"]}
            self.moving_obstacles.update(
                self.positions["robot_0"],
                static_cells,
                self.goals["robot_0"],
                extra_blocked=(
                    self.blockage_manager.get_positions()
                    | other_than_0
                    | set(self.goals.values())
                ),
            )
            protected = (
                all_robot_cells
                | set(self.goals.values())
                | set(self.start_positions.values())
                | {self.charging_station.position}
                | static_cells
            )
            self.blockage_manager.update(protected, self.moving_obstacles.get_positions())

        # Step 6: Termination conditions.
        for aid in self.agent_ids:
            self.agent_done[aid] = (
                self.positions[aid] == self.goals[aid]
                or self.batteries[aid].is_depleted
            )

        all_goals = all(self.positions[aid] == self.goals[aid] for aid in self.agent_ids)
        any_goal = any(self.positions[aid] == self.goals[aid] for aid in self.agent_ids)
        all_done = all(self.agent_done.values())

        if self.mode == "cooperative" and all_goals:
            self.done = True
            self.termination_reason = "all_goals_reached"
        elif self.mode == "competitive" and any_goal:
            self.done = True
            self.termination_reason = "winner_reached_goal"
        elif all_done:
            self.done = True
            self.termination_reason = "battery_depleted"
        elif self.step_count >= self.max_steps:
            self.done = True
            self.termination_reason = "max_steps_reached"

        observations = self._get_observations()
        info = {
            "step_count": self.step_count,
            "positions": dict(self.positions),
            "goals": dict(self.goals),
            "collisions": collisions,
            "robot_collisions_total": self.robot_collisions,
            "batteries": {aid: self.batteries[aid].level for aid in self.agent_ids},
            "episode_rewards": dict(self.episode_rewards),
            "goals_reached": {aid: self.positions[aid] == self.goals[aid] for aid in self.agent_ids},
            "termination_reason": self.termination_reason,
            "mode": self.mode,
        }
        return observations, rewards, dict(self.agent_done), self.done, info
