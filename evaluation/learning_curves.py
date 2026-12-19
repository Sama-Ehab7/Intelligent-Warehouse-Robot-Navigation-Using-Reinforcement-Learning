"""Generate learning curves and algorithm comparison plots."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
            f"Training log has no episode/total_reward columns: {path}"
        )

    if data.empty:
        raise ValueError(f"Training log is empty: {path}")

    return data[["episode", reward_column]].rename(
        columns={reward_column: "total_reward"}
    )


def plot_learning_curves(logs, output_path, overwrite=False):
    """Plot episode rewards for multiple training algorithms."""
    if not logs:
        raise ValueError("At least one training log is required")

    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing plot: {path}")

    fig, ax = plt.subplots(figsize=(12, 6))
    try:
        for name, log_path in logs.items():
            values = read_training_log(log_path)
            ax.plot(
                values["episode"],
                values["total_reward"].rolling(
                    window=50, min_periods=1
                ).mean(),
                label=name,
            )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Average Reward (50-episode window)")
        ax.set_title("Learning Curves")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_comparison(results, output_path, metric, title, ylabel, overwrite=False):
    """Plot a metric comparison across agents from a CSV path or row sequence."""
    if metric not in {"average_reward", "success_rate", "average_steps"}:
        raise ValueError(f"Unsupported comparison metric: {metric}")

    if isinstance(results, (str, Path)):
        data = pd.read_csv(results)
    else:
        rows = list(results)
        if not rows:
            raise ValueError("No evaluation results are available to plot")
        data = pd.DataFrame(rows)

    if data.empty:
        raise ValueError("No evaluation results are available to plot")

    if "agent" not in data.columns or metric not in data.columns:
        raise ValueError(
            f"Comparison data must contain agent and {metric} columns."
        )

    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing plot: {path}")

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        ax.bar(data["agent"].astype(str), pd.to_numeric(data[metric]))
        ax.set_xlabel("Agent")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_reward_comparison(results, output_path, overwrite=False):
    plot_comparison(
        results,
        output_path,
        "average_reward",
        "Average Reward Comparison",
        "Average Reward",
        overwrite=overwrite,
    )


def plot_success_rate_comparison(results, output_path, overwrite=False):
    plot_comparison(
        results,
        output_path,
        "success_rate",
        "Success Rate Comparison",
        "Success Rate",
        overwrite=overwrite,
    )


def main(argv=None):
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing plot files",
    )

    args = parser.parse_args(argv)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    logs = {}

    for item in args.learning_log:
        if "=" not in item:
            raise ValueError("Learning log must use NAME=PATH format")

        name, log_path = item.split("=", 1)
        logs[name] = log_path

    if logs:
        plot_learning_curves(
            logs,
            output / "learning_curves.png",
            overwrite=args.overwrite,
        )
        print("Saved learning_curves.png")

    comparison = Path(args.comparison_csv)

    if comparison.is_file():
        plot_reward_comparison(
            comparison,
            output / "reward_comparison.png",
            overwrite=args.overwrite,
        )
        plot_success_rate_comparison(
            comparison,
            output / "success_rate.png",
            overwrite=args.overwrite,
        )
        print("Saved comparison plots")
    elif not logs:
        raise FileNotFoundError(f"Comparison file not found: {comparison}")

    print(f"Plots saved in: {output}")


if __name__ == "__main__":
    main()
