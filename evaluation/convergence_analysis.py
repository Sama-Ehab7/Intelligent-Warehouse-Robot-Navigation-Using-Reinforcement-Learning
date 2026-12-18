
"""Analyze convergence and training stability of RL agents."""

import argparse
from pathlib import Path

import pandas as pd


WINDOW = 500


def load_log(name, path):
    data = pd.read_csv(path)

    reward_column = (
        "total_reward"
        if "total_reward" in data.columns
        else "reward"
    )

    required = {"episode", reward_column, "success"}

    if not required.issubset(data.columns):
        raise ValueError(f"Missing required columns in {path}")

    data = data.sort_values("episode").copy()
    data["total_reward"] = pd.to_numeric(
        data[reward_column], errors="raise"
    )
    data["success"] = pd.to_numeric(
        data["success"], errors="raise"
    )

    data["reward_ma"] = data["total_reward"].rolling(
        WINDOW, min_periods=WINDOW
    ).mean()

    data["success_ma"] = data["success"].rolling(
        WINDOW, min_periods=WINDOW
    ).mean()

    return name, data


def analyze_agent(name, data):
    final_window = data.tail(WINDOW)

    final_reward = final_window["total_reward"].mean()
    final_success = final_window["success"].mean()
    reward_std = final_window["total_reward"].std()

    best_reward = data["reward_ma"].max()
    best_success = data["success_ma"].max()

    # Plateau check: compare the first and second halves
    # of the final 500 episodes.
    midpoint = len(final_window) // 2

    first_half = final_window.iloc[:midpoint]
    second_half = final_window.iloc[midpoint:]

    reward_change = (
        second_half["total_reward"].mean()
        - first_half["total_reward"].mean()
    )

    plateau = (
        abs(reward_change) <= max(5.0, abs(final_reward) * 0.05)
    )

    return {
        "agent": name,
        "episodes": len(data),
        "final_500_avg_reward": round(final_reward, 2),
        "best_500_avg_reward": round(best_reward, 2),
        "final_500_success_rate": round(final_success * 100, 2),
        "best_500_success_rate": round(best_success * 100, 2),
        "final_500_reward_std": round(reward_std, 2),
        "reward_change_last_250": round(reward_change, 2),
        "possible_plateau": "Yes" if plateau else "No",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze RL training convergence."
    )

    parser.add_argument(
        "--log",
        action="append",
        required=True,
        help="Training log in NAME=PATH format.",
    )

    parser.add_argument(
        "--output",
        default="results/hard_tuned_convergence.csv",
    )

    args = parser.parse_args()

    results = []

    for item in args.log:
        if "=" not in item:
            raise ValueError("Use NAME=PATH format.")

        name, path = item.split("=", 1)

        if not Path(path).is_file():
            raise FileNotFoundError(path)

        agent_name, data = load_log(name, path)

        if len(data) < WINDOW:
            raise ValueError(
                f"{agent_name} needs at least {WINDOW} episodes."
            )

        results.append(analyze_agent(agent_name, data))

    report = pd.DataFrame(results)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)

    print("\nHARD TRAINING CONVERGENCE ANALYSIS")
    print("=" * 90)
    print(report.to_string(index=False))
    print(f"\nSaved report to: {output}")


if __name__ == "__main__":
    main()
    