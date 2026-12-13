"""Plot real training logs and evaluation comparisons with matplotlib."""

import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_training_log(path):
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"episode", "total_reward"}.issubset(reader.fieldnames):
            raise ValueError(f"Training log has no episode/total_reward columns: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Training log is empty: {path}")
    return [(int(row["episode"]), float(row["total_reward"])) for row in rows]


def plot_learning_curves(logs, output_path):
    """Plot name -> CSV path; empty or malformed logs fail clearly."""
    if not logs:
        raise ValueError("At least one training log is required")
    fig, ax = plt.subplots()
    try:
        for name, path in logs.items():
            values = read_training_log(path)
            ax.plot([row[0] for row in values], [row[1] for row in values], label=name)
        ax.set(title="Training Learning Curves", xlabel="Episode", ylabel="Total Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing plot: {path}")
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_comparison(results, output_path, metric, title, ylabel):
    if metric not in {"average_reward", "success_rate"}:
        raise ValueError("Unsupported comparison metric")
    rows = list(results)
    if not rows:
        raise ValueError("No evaluation results are available to plot")
    fig, ax = plt.subplots()
    try:
        names = [row["agent"] for row in rows]
        values = [float(row[metric]) for row in rows]
        ax.bar(names, values)
        ax.set(title=title, ylabel=ylabel, xlabel="Agent")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing plot: {path}")
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_reward_comparison(results, output_path):
    return plot_comparison(results, output_path, "average_reward", "Average Reward Comparison", "Average Reward")


def plot_success_rate_comparison(results, output_path):
    return plot_comparison(results, output_path, "success_rate", "Success Rate Comparison", "Success Rate")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate plots from actual training/evaluation CSV files")
    parser.add_argument("--learning-log", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--comparison-csv", default="results/comparison_results.csv")
    parser.add_argument("--output-dir", default="results/plots")
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if args.learning_log:
        logs = {}
        for entry in args.learning_log:
            if "=" not in entry:
                parser.error("--learning-log must use NAME=PATH")
            name, path = entry.split("=", 1)
            logs[name] = path
        plot_learning_curves(logs, output / "learning_curves.png")
    comparison = Path(args.comparison_csv)
    if comparison.exists():
        with comparison.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        plot_reward_comparison(rows, output / "reward_comparison.png")
        plot_success_rate_comparison(rows, output / "success_rate.png")
    elif not args.learning_log:
        parser.error("No learning log or comparison CSV was provided")


if __name__ == "__main__":
    main()
