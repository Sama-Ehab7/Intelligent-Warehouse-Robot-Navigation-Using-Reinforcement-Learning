"""Task allocation and coordination utilities for Multi-Agent RL (Bonus Challenge 2)."""

from __future__ import annotations


class TaskAllocator:
    """Assigns delivery goals to multiple warehouse robots based on proximity and availability."""

    def __init__(self, delivery_goals=None):
        self.default_goals = list(delivery_goals or [(11, 11), (0, 11)])

    def assign(self, robot_positions, goals=None):
        """Greedily assign distinct goals to robots to minimize total Manhattan distance."""
        target_goals = list(goals or self.default_goals)
        if len(target_goals) < len(robot_positions):
            raise ValueError("Not enough goals for all robots")

        remaining = list(target_goals)
        assignments = {}
        for agent_id, pos in robot_positions.items():
            best_goal = min(
                remaining,
                key=lambda g: abs(pos[0] - g[0]) + abs(pos[1] - g[1]),
            )
            assignments[agent_id] = tuple(best_goal)
            remaining.remove(best_goal)
        return assignments
