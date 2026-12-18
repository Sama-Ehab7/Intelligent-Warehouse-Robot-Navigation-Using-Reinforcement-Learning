
"""Fair evaluation and comparison of warehouse RL agents."""

import argparse
import csv
from pathlib import Path

from evaluation.evaluate_agents import evaluate_agent
from environment.warehouse_env import WarehouseEnv


def compare_agents(
    agents,
    env_factory,
    episodes=20,
    seed=None,
    output_path=None,
):
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    results = []
    unavailable = []

    for name, agent in agents.items():
        if agent is None:
            unavailable.append(name)
            continue

        env = env_factory()
        metrics = evaluate_agent(
            agent,
            env,
            episodes=episodes,
            seed=seed,
        )

        results.append({
            "agent": name,
            "average_reward": metrics["average_reward"],
            "success_rate": metrics["success_rate"],
            "average_steps": metrics["average_steps"],
            "failure_rate": metrics["failure_rate"],
            "episodes": episodes,
            "difficulty": metrics["difficulty"],
            "seed": seed,
        })

    if output_path is not None and results:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(results[0]),
            )
            writer.writeheader()
            writer.writerows(results)

    return {
        "results": results,
        "unavailable": unavailable,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare warehouse reinforcement learning agents"
    )

    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default="medium",
    )

    parser.add_argument(
        "--q-learning-model",
        default="models/q_learning.pkl",
    )
    parser.add_argument(
        "--sarsa-model",
        default="models/sarsa.pkl",
    )
    parser.add_argument(
        "--expected-sarsa-model",
        default="models/expected_sarsa.pkl",
    )
    parser.add_argument(
        "--output",
        default="results/comparison_results.csv",
    )

    args = parser.parse_args(argv)

    from agents.q_learning import QLearningAgent
    from agents.sarsa import SARSAAgent
    from agents.expected_sarsa import ExpectedSARSAAgent

    agents = {}
    unavailable = []

    model_loaders = [
        ("Q-Learning", args.q_learning_model, QLearningAgent.load),
        ("SARSA", args.sarsa_model, SARSAAgent.load),
        (
            "Expected SARSA",
            args.expected_sarsa_model,
            ExpectedSARSAAgent.load,
        ),
    ]

    for name, path, loader in model_loaders:
        try:
            agents[name] = loader(path)
            print(f"Loaded {name}: {path}")
        except Exception as exc:
            unavailable.append(
                f"{name}: {path} unavailable ({exc})"
            )

    env_factory = lambda: WarehouseEnv(
        difficulty=args.difficulty,
        seed=args.seed,
    )

    report = compare_agents(
        agents,
        env_factory,
        episodes=args.episodes,
        seed=args.seed,
        output_path=args.output,
    )

    unavailable.extend(report["unavailable"])

    for message in unavailable:
        print(f"Unavailable: {message}")

    if report["results"]:
        print("\nComparison results:")

        for result in report["results"]:
            print(
                f"{result['agent']}: "
                f"reward={result['average_reward']:.2f}, "
                f"success={result['success_rate']:.2%}, "
                f"steps={result['average_steps']:.2f}"
            )

        print(
            f"\nSaved {len(report['results'])} results "
            f"to {args.output}"
        )
    else:
        print("No agents with loadable models.")


if __name__ == "__main__":
    main()
