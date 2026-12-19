
"""Train an Expected SARSA agent in the warehouse environment."""

import argparse
import csv
from pathlib import Path

from agents.expected_sarsa import ExpectedSARSAAgent
from environment.warehouse_env import WarehouseEnv


def train_expected_sarsa(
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
    model_path="models/expected_sarsa.pkl",
    log_path="logs/expected_sarsa.csv",
):
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    model_path = Path(model_path)
    log_path = Path(log_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        raise FileExistsError(f"Model already exists: {model_path}")

    if log_path.exists():
        raise FileExistsError(f"Log already exists: {log_path}")

    env = WarehouseEnv(
        difficulty=difficulty,
        adaptive_difficulty=adaptive_difficulty,
        max_steps=max_steps,
        seed=seed,
    )

    agent = ExpectedSARSAAgent(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )

    results = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done and steps < max_steps:
            action = agent.choose_action(state, training=True)

            next_state, reward, done, info = env.step(action)

            agent.update(
                state,
                action,
                reward,
                next_state,
                done,
            )

            total_reward += reward
            steps += 1
            state = next_state

        agent.decay_epsilon()

        results.append({
            "episode": episode,
            "total_reward": float(total_reward),
            "steps": steps,
            "success": int(
                getattr(env.termination_reason, "name", "")
                == "GOAL_REACHED"
            ),
            "epsilon": agent.epsilon,
            "battery_level": env.battery.level,
            "terminal_reason": (
                env.termination_reason.value
                if env.termination_reason is not None
                else None
            ),
            "difficulty": difficulty,
        })

    agent.save(model_path)

    fieldnames = [
        "episode",
        "total_reward",
        "steps",
        "success",
        "epsilon",
        "battery_level",
        "terminal_reason",
        "difficulty",
    ]

    with log_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(
        f"Completed {episodes} episodes; "
        f"saved {len(agent.q_table)} states."
    )

    return agent, results


def main():
    parser = argparse.ArgumentParser(
        description="Train an Expected SARSA warehouse agent."
    )

    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--discount-factor", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--min-epsilon", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--adaptive-difficulty", action="store_true")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument(
        "--model-path",
        default="models/expected_sarsa.pkl",
    )
    parser.add_argument(
        "--log-path",
        default="logs/expected_sarsa.csv",
    )

    args = parser.parse_args()

    train_expected_sarsa(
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


if __name__ == "__main__":
    main()
