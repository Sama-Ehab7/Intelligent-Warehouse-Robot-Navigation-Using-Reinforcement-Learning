
"""Evaluate Q-value Ensemble against its three individual agents."""

import argparse
from pathlib import Path

from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.expected_sarsa import ExpectedSARSAAgent
from agents.ensemble import EnsembleAgent
from environment.warehouse_env import WarehouseEnv
from evaluation.compare_algorithms import compare_agents


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the warehouse Ensemble against individual agents"
    )

    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default="medium",
    )
    parser.add_argument("--output", default=None)

    parser.add_argument(
        "--q-model",
        default=None,
        help="Optional custom Q-Learning model path",
    )
    parser.add_argument(
        "--sarsa-model",
        default=None,
        help="Optional custom SARSA model path",
    )
    parser.add_argument(
        "--expected-sarsa-model",
        default=None,
        help="Optional custom Expected SARSA model path",
    )

    args = parser.parse_args()
    difficulty = args.difficulty

    models = {
        "Q-Learning": (
            args.q_model or f"models/q_learning_{difficulty}.pkl",
            QLearningAgent.load,
        ),
        "SARSA": (
            args.sarsa_model or f"models/sarsa_{difficulty}.pkl",
            SARSAAgent.load,
        ),
        "Expected SARSA": (
            args.expected_sarsa_model
            or f"models/expected_sarsa_{difficulty}.pkl",
            ExpectedSARSAAgent.load,
        ),
    }

    output_path = args.output or (
        f"results/ensemble_comparison_{difficulty}.csv"
    )

    agents = {}

    for name, (model_path, loader) in models.items():
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Missing model for {name}: {model_path}"
            )

        agents[name] = loader(model_path)
        print(f"Loaded {name}: {model_path}")

    agents["Ensemble (Q-value averaging)"] = EnsembleAgent(
        agents["Q-Learning"],
        agents["SARSA"],
        agents["Expected SARSA"],
    )

    report = compare_agents(
        agents,
        env_factory=lambda: WarehouseEnv(
            difficulty=difficulty,
            seed=args.seed,
        ),
        episodes=args.episodes,
        seed=args.seed,
        output_path=output_path,
    )

    print(f"\n{difficulty.upper()} Evaluation Results")
    print("-" * 75)

    for result in report["results"]:
        print(
            f"{result['agent']:<32} "
            f"Reward: {result['average_reward']:>8.2f} | "
            f"Success: {result['success_rate']:>6.1%} | "
            f"Steps: {result['average_steps']:>6.2f}"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
