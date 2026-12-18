
"""Generate learning curves and algorithm comparison plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def read_training_log(path):
    """Read training logs with either supported reward column name."""
    data = pd.read_csv(path)

    reward_column = (
        "total_reward" if "total_reward" in data.columns else "reward"
    )

    required = {"episode", reward_column}
    if not required.issubset(data.columns):
        raise ValueError(
            f"Training log must contain episode and reward columns: {path}"
        )

    return data[["episode", reward_column]].rename(
        columns={reward_column: "total_reward"}
    )


def plot_learning_curves(logs, output_path):
    """Plot episode rewards for multiple training algorithms."""
    plt.figure(figsize=(12, 6))

    for name, path in logs.items():
        values = read_training_log(path)
        plt.plot(
            values["episode"],
            values["total_reward"].rolling(
                window=50, min_periods=1
            ).mean(),
            label=name,
        )

    plt.xlabel("Episode")
    plt.ylabel("Average Reward (50-episode window)")
    plt.title("Learning Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_comparison(results, output_path, metric, title, ylabel):
    """Plot a metric comparison across agents."""
    data = pd.read_csv(results)

    if "agent" not in data.columns or metric not in data.columns:
        raise ValueError(
            f"Comparison CSV must contain agent and {metric} columns."
        )

    plt.figure(figsize=(10, 6))
    plt.bar(data["agent"], data[metric])
    plt.xlabel("Agent")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_reward_comparison(results, output_path):
    plot_comparison(
        results,
        output_path,
        "average_reward",
        "Average Reward Comparison",
        "Average Reward",
    )


def plot_success_rate_comparison(results, output_path):
    plot_comparison(
        results,
        output_path,
        "success_rate",
        "Success Rate Comparison",
        "Success Rate",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate RL learning curves and comparison plots"
    )

    parser.add_argument(
        "--learning-log",
        action="append",
        default=[],
        help="Training log in NAME=PATH format",
    )
    parser.add_argument(
        "--comparison-csv",
        default="results/comparison_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/plots",
    )

    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    logs = {}

    for item in args.learning_log:
        if "=" not in item:
            raise ValueError(
                "Learning log must use NAME=PATH format"
            )

        name, path = item.split("=", 1)
        logs[name] = path

    if logs:
        plot_learning_curves(
            logs,
            output / "learning_curves.png",
        )
        print("Saved learning_curves.png")

    comparison = Path(args.comparison_csv)

    if comparison.is_file():
        plot_reward_comparison(
            comparison,
            output / "reward_comparison.png",
        )
        plot_success_rate_comparison(
            comparison,
            output / "success_rate.png",
        )
        print("Saved comparison plots")
    elif not logs:
        raise FileNotFoundError(
            f"Comparison file not found: {comparison}"
        )

    print(f"Plots saved in: {output}")


if __name__ == "__main__":
    main()
