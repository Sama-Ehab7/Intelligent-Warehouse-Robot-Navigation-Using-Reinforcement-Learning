"""Evaluate trained Multi-Agent RL robots in the shared warehouse (Bonus Challenge 2)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from agents.multi_agent import MultiAgentController, MultiAgentWarehouseEnv


def evaluate_multi_agent(controller, env, episodes=50, seed=100):
    """Evaluate a MultiAgentController greedily across multiple episodes."""
    blockage_rng = getattr(getattr(env, "blockage_manager", None), "random", None)
    original_rng_state = blockage_rng.getstate() if blockage_rng is not None else None
    rows = []
    try:
        for ep in range(episodes):
            if seed is not None and blockage_rng is not None:
                blockage_rng.seed(int(seed) + ep)
            obs = env.reset()
            done = False
            info = {}
            while not done:
                actions = controller.choose_actions(obs, training=False)
                obs, rewards, agent_dones, done, info = env.step(actions)

            team_reward = sum(info["episode_rewards"].values())
            rows.append({
                "episode": ep + 1,
                "team_reward": team_reward,
                "robot_0_reward": info["episode_rewards"]["robot_0"],
                "robot_1_reward": info["episode_rewards"]["robot_1"],
                "steps": info["step_count"],
                "all_goals_reached": all(info["goals_reached"].values()),
                "robot_0_success": info["goals_reached"]["robot_0"],
                "robot_1_success": info["goals_reached"]["robot_1"],
                "robot_collisions": info["robot_collisions_total"],
                "terminal_reason": info["termination_reason"],
            })
    finally:
        if original_rng_state is not None:
            blockage_rng.setstate(original_rng_state)

    return {
        "episodes": len(rows),
        "average_team_reward": mean(r["team_reward"] for r in rows),
        "robot_0_avg_reward": mean(r["robot_0_reward"] for r in rows),
        "robot_1_avg_reward": mean(r["robot_1_reward"] for r in rows),
        "team_success_rate": sum(r["all_goals_reached"] for r in rows) / len(rows),
        "robot_0_success_rate": sum(r["robot_0_success"] for r in rows) / len(rows),
        "robot_1_success_rate": sum(r["robot_1_success"] for r in rows) / len(rows),
        "average_steps": mean(r["steps"] for r in rows),
        "average_robot_collisions": mean(r["robot_collisions"] for r in rows),
        "episode_results": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate trained Multi-Agent RL model.")
    parser.add_argument("--model", default="models/multi_agent_medium.pkl")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--mode", choices=("cooperative", "competitive"), default="cooperative")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", default="results/multi_agent_evaluation.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    ctrl = MultiAgentController.load(args.model)
    env = MultiAgentWarehouseEnv(
        num_agents=len(ctrl.agent_ids),
        mode=args.mode,
        difficulty=args.difficulty,
        seed=args.seed,
    )
    metrics = evaluate_multi_agent(ctrl, env, episodes=args.episodes, seed=args.seed)

    row = {
        "agent": f"Multi-Agent IQL ({args.mode}, {len(ctrl.agent_ids)} robots)",
        "average_team_reward": round(metrics["average_team_reward"], 2),
        "robot_0_avg_reward": round(metrics["robot_0_avg_reward"], 2),
        "robot_1_avg_reward": round(metrics["robot_1_avg_reward"], 2),
        "team_success_rate": round(metrics["team_success_rate"], 4),
        "robot_0_success_rate": round(metrics["robot_0_success_rate"], 4),
        "robot_1_success_rate": round(metrics["robot_1_success_rate"], 4),
        "average_steps": round(metrics["average_steps"], 2),
        "average_robot_collisions": round(metrics["average_robot_collisions"], 2),
        "difficulty": args.difficulty,
        "episodes": args.episodes,
        "seed": args.seed,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w" if args.overwrite else "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([row])

    print("\nMULTI-AGENT RL EVALUATION")
    print("=" * 85)
    print(
        f"Team Success: {metrics['team_success_rate']:.1%} "
        f"(R0: {metrics['robot_0_success_rate']:.1%}, R1: {metrics['robot_1_success_rate']:.1%}) | "
        f"Team Reward: {metrics['average_team_reward']:.2f} | "
        f"Avg Steps: {metrics['average_steps']:.2f} | "
        f"Avg Robot Collisions: {metrics['average_robot_collisions']:.2f}"
    )


if __name__ == "__main__":
    main()
