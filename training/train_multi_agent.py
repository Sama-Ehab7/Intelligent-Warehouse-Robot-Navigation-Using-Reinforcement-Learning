"""Train cooperating Multi-Agent RL robots in the shared warehouse (Bonus Challenge 2)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from agents.multi_agent import MultiAgentController, MultiAgentWarehouseEnv


def train_multi_agent(
    episodes=1500,
    num_agents=2,
    mode="cooperative",
    difficulty="medium",
    max_steps=200,
    learning_rate=0.25,
    discount_factor=0.95,
    epsilon_decay=0.996,
    min_epsilon=0.02,
    seed=42,
    model_path="models/multi_agent_medium.pkl",
    log_path="logs/multi_agent_medium.csv",
    overwrite=False,
):
    """Train >=2 independent peer-aware Q-Learning robots in the shared warehouse."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    env = MultiAgentWarehouseEnv(
        num_agents=num_agents,
        mode=mode,
        difficulty=difficulty,
        max_steps=max_steps,
        seed=seed,
    )
    controller = MultiAgentController(
        agent_ids=env.agent_ids,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )

    records = []
    for ep in range(1, episodes + 1):
        obs = env.reset()
        done = False
        info = {}
        while not done:
            actions = controller.choose_actions(obs, training=True)
            next_obs, rewards, agent_dones, done, info = env.step(actions)
            controller.update(obs, actions, rewards, next_obs, agent_dones, done)
            obs = next_obs

        controller.decay_epsilon()
        team_reward = sum(info["episode_rewards"].values())
        all_reached = int(all(info["goals_reached"].values()))
        records.append({
            "episode": ep,
            "total_reward": round(team_reward, 2),
            "robot_0_reward": round(info["episode_rewards"]["robot_0"], 2),
            "robot_1_reward": round(info["episode_rewards"]["robot_1"], 2),
            "steps": info["step_count"],
            "success": all_reached,
            "robot_collisions": info["robot_collisions_total"],
            "epsilon": round(controller.epsilon, 5),
            "terminal_reason": info["termination_reason"],
            "mode": mode,
            "difficulty": difficulty,
        })

    if model_path:
        controller.save(model_path, overwrite=overwrite)

    if log_path and records:
        dest = Path(log_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode_flag = "w" if overwrite else "x"
        with dest.open(mode_flag, newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    return controller, records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Multi-Agent RL warehouse robots.")
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--mode", choices=("cooperative", "competitive"), default="cooperative")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    model_path = args.model_path or f"models/multi_agent_{args.difficulty}.pkl"
    log_path = args.log_path or f"logs/multi_agent_{args.difficulty}.csv"
    controller, records = train_multi_agent(
        episodes=args.episodes,
        num_agents=args.num_agents,
        mode=args.mode,
        difficulty=args.difficulty,
        seed=args.seed,
        model_path=model_path,
        log_path=log_path,
        overwrite=args.overwrite,
    )
    tail = records[-100:] if len(records) >= 100 else records
    sr = sum(r["success"] for r in tail) / len(tail)
    avg_r = sum(r["total_reward"] for r in tail) / len(tail)
    avg_c = sum(r["robot_collisions"] for r in tail) / len(tail)
    print(
        f"Multi-Agent training complete ({len(records)} eps, {args.mode}, {args.difficulty}): "
        f"r0={len(controller.q_tables['robot_0'])}, r1={len(controller.q_tables['robot_1'])}, "
        f"last-100 team_success={sr:.1%}, team_reward={avg_r:.2f}, avg_robot_collisions={avg_c:.2f}"
    )


if __name__ == "__main__":
    main()
