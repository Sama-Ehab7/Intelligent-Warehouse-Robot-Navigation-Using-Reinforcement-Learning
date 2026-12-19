
"""Train tabular Q-Learning for the warehouse environment."""

import argparse
import csv
from pathlib import Path

from agents.q_learning import QLearningAgent
from environment.warehouse_env import WarehouseEnv


def train_q_learning(
    episodes=5000,
    learning_rate=0.1,
    discount_factor=0.95,
    epsilon=1.0,
    epsilon_decay=0.995,
    min_epsilon=0.01,
    seed=None,
    difficulty="medium",
    adaptive_difficulty=False,
    max_steps=200,
    model_path="models/q_learning.pkl",
    log_path="logs/q_learning.csv",
):
    """Train Q-Learning and save the model and episode log."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")

    model_destination = Path(model_path)
    log_destination = Path(log_path)

    if model_destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model: {model_destination}"
        )

    if log_destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing training log: {log_destination}"
        )

    model_destination.parent.mkdir(parents=True, exist_ok=True)
    log_destination.parent.mkdir(parents=True, exist_ok=True)

    env = WarehouseEnv(
        difficulty=difficulty,
        adaptive_difficulty=adaptive_difficulty,
        max_steps=max_steps,
        seed=seed,
    )

    agent = QLearningAgent(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )

    records = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False
        info = {}

        while not done:
            action = agent.choose_action(state, training=True)

            next_state, reward, done, info = env.step(action)

            agent.update(
                state,
                action,
                reward,
                next_state,
                done,
            )

            total_reward += float(reward)
            state = next_state

        agent.decay_epsilon()

        records.append({
            "episode": episode,
            "total_reward": total_reward,
            "steps": info["step_count"],
            "success": int(
                info["termination_reason"] == "goal_reached"
            ),
            "epsilon": agent.epsilon,
            "battery_level": info["battery_level"],
            "terminal_reason": info["termination_reason"],
            "difficulty": difficulty,
        })

    agent.save(model_path)

    with log_destination.open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)

    return agent, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--discount-factor", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--min-epsilon", type=float, default=0.01)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default="medium",
    )
    parser.add_argument(
        "--adaptive-difficulty",
        action="store_true",
        help="Enable automatic performance-based difficulty adaptation",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument(
        "--model-path",
        default="models/q_learning.pkl",
    )
    parser.add_argument(
        "--log-path",
        default="logs/q_learning.csv",
    )

    args = parser.parse_args(argv)

    agent, records = train_q_learning(
        episodes=args.episodes,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        epsilon=args.epsilon,
        epsilon_decay=args.epsilon_decay,
        min_epsilon=args.min_epsilon,
        seed=args.seed,
        difficulty=args.difficulty,
        adaptive_difficulty=args.adaptive_difficulty,
        max_steps=args.max_steps,
        model_path=args.model_path,
        log_path=args.log_path,
    )

    print(
        f"Completed {len(records)} episodes; "
        f"saved {len(agent.q_table)} states."
    )


if __name__ == "__main__":
    main()
