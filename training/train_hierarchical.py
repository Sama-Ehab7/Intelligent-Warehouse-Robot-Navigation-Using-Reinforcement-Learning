"""Train the two-level Hierarchical RL Agent (Bonus Challenge 5)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from agents.hierarchical import HierarchicalAgent, HighLevelAgent, LowLevelAgent
from environment.warehouse_env import WarehouseEnv


def train_hierarchical(
    episodes=1500,
    difficulty="medium",
    adaptive_difficulty=False,
    max_steps=200,
    max_subgoal_steps=30,
    hl_lr=0.15,
    ll_lr=0.25,
    discount_factor=0.95,
    epsilon_decay=0.996,
    min_epsilon=0.02,
    seed=42,
    model_path="models/hierarchical_medium.pkl",
    log_path="logs/hierarchical_medium.csv",
    overwrite=False,
):
    """Train both High-Level SMDP and Low-Level Goal-Conditioned Q-Learning policies."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    env = WarehouseEnv(
        difficulty=difficulty,
        adaptive_difficulty=adaptive_difficulty,
        max_steps=max_steps,
        seed=seed,
    )
    hl = HighLevelAgent(
        learning_rate=hl_lr,
        discount_factor=discount_factor,
        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )
    ll = LowLevelAgent(
        learning_rate=ll_lr,
        discount_factor=discount_factor,
        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=None if seed is None else seed + 101,
    )
    agent = HierarchicalAgent(
        high_level_agent=hl,
        low_level_agent=ll,
        max_subgoal_steps=max_subgoal_steps,
        max_battery=env.battery.max_battery,
        seed=seed,
    )

    records = []
    for ep in range(1, episodes + 1):
        state = env.reset()
        agent.reset_episode(max_battery=env.battery.max_battery)
        total_reward = 0.0
        steps = 0
        done = False
        info = {}

        while not done and steps < max_steps:
            action = agent.choose_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.observe_transition(
                state, action, reward, next_state, done, info=info, training=True
            )
            total_reward += float(reward)
            steps += 1
            state = next_state

        agent.decay_epsilon()
        status = agent.get_status()
        records.append({
            "episode": ep,
            "total_reward": round(total_reward, 2),
            "steps": steps,
            "success": int(info.get("termination_reason") == "goal_reached"),
            "hl_epsilon": round(agent.high_level.epsilon, 5),
            "ll_epsilon": round(agent.low_level.epsilon, 5),
            "subgoal_switches": status["subgoal_switches"],
            "completed_subgoals": status["completed_subgoals"],
            "battery_level": info.get("battery_level"),
            "terminal_reason": info.get("termination_reason"),
            "difficulty": difficulty,
        })

    if model_path:
        agent.save(model_path, overwrite=overwrite)

    if log_path and records:
        dest = Path(log_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "x"
        with dest.open(mode, newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    return agent, records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Hierarchical RL Agent.")
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--adaptive-difficulty", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    model_path = args.model_path or f"models/hierarchical_{args.difficulty}.pkl"
    log_path = args.log_path or f"logs/hierarchical_{args.difficulty}.csv"
    agent, records = train_hierarchical(
        episodes=args.episodes,
        difficulty=args.difficulty,
        adaptive_difficulty=args.adaptive_difficulty,
        seed=args.seed,
        model_path=model_path,
        log_path=log_path,
        overwrite=args.overwrite,
    )
    tail = records[-100:] if len(records) >= 100 else records
    sr = sum(r["success"] for r in tail) / len(tail)
    avg_r = sum(r["total_reward"] for r in tail) / len(tail)
    print(
        f"Hierarchical training complete ({len(records)} eps, {args.difficulty}): "
        f"HL states={len(agent.high_level.q_table)}, LL states={len(agent.low_level.q_table)}, "
        f"last-100 success={sr:.1%}, avg_reward={avg_r:.2f}"
    )


if __name__ == "__main__":
    main()
