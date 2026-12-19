"""Online Reinforcement Learning training/adaptation runner (Bonus Challenge 3)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from agents.online import OnlineRLAgent
from environment.config import (
    EXTRA_MOVING_OBSTACLE_PATHS,
    MOVING_OBSTACLE_PATHS,
    STATIC_OBSTACLES,
)
from environment.grid import WarehouseGrid
from environment.warehouse_env import WarehouseEnv


# Additional obstacles placed directly on the learned corridor while keeping detours open.
SHIFTED_EXTRA_OBSTACLES = ((2, 6), (6, 9))


def create_shifted_env(
    base_difficulty="medium",
    extra_obstacles=SHIFTED_EXTRA_OBSTACLES,
    blockage_probability=0.07,
    extra_moving_obstacles=0,
    max_battery=None,
    seed=None,
    max_steps=200,
):
    """Create a warehouse environment with post-deployment environmental changes."""
    env = WarehouseEnv(difficulty=base_difficulty, max_steps=max_steps, seed=seed)

    if extra_obstacles:
        obstacles = set(STATIC_OBSTACLES) | {tuple(cell) for cell in extra_obstacles}
        new_grid = WarehouseGrid(
            width=env.grid.width,
            height=env.grid.height,
            start=env.start_position,
            goal=env.goal_position,
            obstacles=obstacles,
            shelves=env.grid.shelves,
        )
        env.grid = new_grid
        env.blockage_manager.eligible_positions = [
            (x, y)
            for y in range(new_grid.height)
            for x in range(new_grid.width)
            if new_grid.is_walkable((x, y))
            and (x, y) not in {env.start_position, env.goal_position, env.charging_station.position}
        ]

    if blockage_probability is not None:
        env.blockage_manager.probability = float(blockage_probability)

    if extra_moving_obstacles > 0:
        all_paths = MOVING_OBSTACLE_PATHS + EXTRA_MOVING_OBSTACLE_PATHS
        target_count = min(len(all_paths), len(env.moving_obstacles.obstacles) + extra_moving_obstacles)
        env._set_moving_obstacles(all_paths[:target_count])

    if max_battery is not None:
        env.battery.max_battery = int(max_battery)
        env.battery.reset()

    return env


def run_online_adaptation(
    online_agent,
    env,
    episodes=150,
    seed=None,
    max_steps=None,
):
    """Run continuous online learning episodes without resetting learned Q-values."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    blockage_rng = getattr(getattr(env, "blockage_manager", None), "random", None)
    limit = max_steps or env.max_steps
    records = []

    for ep in range(1, episodes + 1):
        if seed is not None and blockage_rng is not None:
            blockage_rng.seed(int(seed) + ep)

        state = env.reset()
        action = online_agent.choose_action(state, training=True)
        total_reward = 0.0
        steps = 0
        done = False
        info = {}

        while not done and steps < limit:
            next_state, reward, done, info = env.step(action)
            total_reward += float(reward)
            steps += 1

            if done:
                online_agent.update(state, action, reward, next_state=next_state, done=True)
            else:
                next_action = online_agent.choose_action(next_state, training=True)
                online_agent.update(
                    state,
                    action,
                    reward,
                    next_state=next_state,
                    done=False,
                    next_action=next_action,
                )
                state, action = next_state, next_action

        success = info.get("termination_reason") == "goal_reached"
        record = online_agent.end_episode(total_reward, success, steps)
        records.append(record)

    return records


def train_online(
    base_model_path="models/q_learning_medium.pkl",
    agent_type="q_learning",
    episodes=150,
    online_lr=0.25,
    online_epsilon=0.20,
    epsilon_decay=0.985,
    min_epsilon=0.02,
    seed=42,
    output_model_path="models/online_adapted_q_learning.pkl",
    output_log_path="logs/online_adaptation.csv",
    overwrite=False,
):
    """Load a pre-trained agent, adapt online in a shifted warehouse, and persist it."""
    agent = OnlineRLAgent.from_model_file(
        base_model_path,
        agent_type=agent_type,
        online_learning_rate=online_lr,
        online_epsilon=online_epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )
    env = create_shifted_env(seed=seed)
    records = run_online_adaptation(agent, env, episodes=episodes, seed=seed)

    if output_model_path:
        agent.save(output_model_path, overwrite=overwrite)

    if output_log_path and records:
        log_dest = Path(output_log_path)
        log_dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "x"
        with log_dest.open(mode, newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    return agent, records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adapt a pre-trained RL agent online.")
    parser.add_argument("--base-model", default="models/q_learning_medium.pkl")
    parser.add_argument("--agent-type", default="q_learning", choices=("q_learning", "sarsa", "expected_sarsa"))
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-model", default="models/online_adapted_q_learning.pkl")
    parser.add_argument("--output-log", default="logs/online_adaptation.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    agent, records = train_online(
        base_model_path=args.base_model,
        agent_type=args.agent_type,
        episodes=args.episodes,
        online_lr=args.lr,
        online_epsilon=args.epsilon,
        seed=args.seed,
        output_model_path=args.output_model,
        output_log_path=args.output_log,
        overwrite=args.overwrite,
    )
    tail = records[-30:] if len(records) >= 30 else records
    sr = sum(r["success"] for r in tail) / len(tail)
    avg_r = sum(r["total_reward"] for r in tail) / len(tail)
    print(
        f"Online adaptation finished ({len(records)} eps): "
        f"updates={agent.updates_applied}, states={agent.initial_state_count}->{len(agent.q_table)}, "
        f"final_window_success={sr:.1%}, final_window_reward={avg_r:.2f}"
    )


if __name__ == "__main__":
    main()
