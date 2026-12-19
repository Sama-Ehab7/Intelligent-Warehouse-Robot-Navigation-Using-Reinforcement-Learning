"""Evaluate Hierarchical RL Agent and compare against flat RL baselines (Bonus Challenge 5)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from agents.expected_sarsa import ExpectedSARSAAgent
from agents.hierarchical import HierarchicalAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.warehouse_env import WarehouseEnv
from evaluation.evaluate_agents import evaluate_agent


def evaluate_hierarchical_agent(agent, env, episodes=50, seed=100):
    """Evaluate a trained HierarchicalAgent greedily without updating its Q-tables."""
    blockage_rng = getattr(getattr(env, "blockage_manager", None), "random", None)
    original_rng_state = blockage_rng.getstate() if blockage_rng is not None else None
    rows = []
    try:
        for ep in range(episodes):
            if seed is not None and blockage_rng is not None:
                blockage_rng.seed(int(seed) + ep)
            state = env.reset()
            agent.reset_episode(max_battery=env.battery.max_battery)
            total_reward = 0.0
            steps = 0
            done = False
            info = {}

            while not done and steps < env.max_steps:
                action = agent.choose_action(state, training=False)
                next_state, reward, done, info = env.step(action)
                agent.observe_transition(
                    state, action, reward, next_state, done, info=info, training=False
                )
                total_reward += float(reward)
                steps += 1
                state = next_state

            status = agent.get_status()
            rows.append({
                "episode": ep + 1,
                "total_reward": total_reward,
                "steps": steps,
                "success": info.get("termination_reason") == "goal_reached",
                "subgoal_switches": status["subgoal_switches"],
                "completed_subgoals": status["completed_subgoals"],
                "terminal_reason": info.get("termination_reason"),
            })
    finally:
        if original_rng_state is not None:
            blockage_rng.setstate(original_rng_state)

    return {
        "average_reward": mean(r["total_reward"] for r in rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "average_steps": mean(r["steps"] for r in rows),
        "average_subgoal_switches": mean(r["subgoal_switches"] for r in rows),
        "average_completed_subgoals": mean(r["completed_subgoals"] for r in rows),
        "episodes": len(rows),
        "episode_results": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Hierarchical RL vs flat RL baselines.")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--hierarchical-model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    h_path = args.hierarchical_model or f"models/hierarchical_{args.difficulty}.pkl"
    h_agent = HierarchicalAgent.load(h_path)
    h_metrics = evaluate_hierarchical_agent(
        h_agent, WarehouseEnv(difficulty=args.difficulty, seed=args.seed), episodes=args.episodes, seed=args.seed
    )

    rows = [{
        "agent": "Hierarchical RL (2-Level Options)",
        "average_reward": round(h_metrics["average_reward"], 2),
        "success_rate": round(h_metrics["success_rate"], 4),
        "average_steps": round(h_metrics["average_steps"], 2),
        "avg_subgoal_switches": round(h_metrics["average_subgoal_switches"], 2),
        "difficulty": args.difficulty,
        "episodes": args.episodes,
        "seed": args.seed,
    }]

    suffix = "hard_tuned" if args.difficulty == "hard" else args.difficulty
    baselines = [
        ("Flat Q-Learning", f"models/q_learning_{suffix}.pkl", QLearningAgent.load),
        ("Flat SARSA", f"models/sarsa_{suffix}.pkl", SARSAAgent.load),
        ("Flat Expected SARSA", f"models/expected_sarsa_{suffix}.pkl", ExpectedSARSAAgent.load),
    ]
    for name, path, loader in baselines:
        if Path(path).is_file() and Path(path).stat().st_size > 0:
            agent = loader(path)
            m = evaluate_agent(
                agent, WarehouseEnv(difficulty=args.difficulty, seed=args.seed), episodes=args.episodes, seed=args.seed
            )
            rows.append({
                "agent": name,
                "average_reward": round(m["average_reward"], 2),
                "success_rate": round(m["success_rate"], 4),
                "average_steps": round(m["average_steps"], 2),
                "avg_subgoal_switches": 0.0,
                "difficulty": args.difficulty,
                "episodes": args.episodes,
                "seed": args.seed,
            })

    out_path = Path(args.output or f"results/hierarchical_comparison_{args.difficulty}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with out_path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nHIERARCHICAL VS FLAT BASELINES ({args.difficulty.upper()}, {args.episodes} eps, seed={args.seed})")
    print("=" * 85)
    for row in rows:
        print(
            f"{row['agent']:<34} | Rew: {row['average_reward']:>7.2f} "
            f"| SR: {row['success_rate']:>6.1%} | Steps: {row['average_steps']:>5.2f} "
            f"| Switches: {row['avg_subgoal_switches']:>4.1f}"
        )


if __name__ == "__main__":
    main()
