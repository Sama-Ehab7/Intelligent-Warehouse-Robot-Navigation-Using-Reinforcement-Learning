"""Compare Online RL Agent against a Fixed Policy baseline (Bonus Challenge 3)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents.expected_sarsa import ExpectedSARSAAgent
from agents.online import FixedPolicyAgent, OnlineRLAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.warehouse_env import WarehouseEnv
from training.train_online import create_shifted_env, run_online_adaptation


def _run_fixed_episodes(fixed_agent, env, episodes, seed):
    blockage_rng = getattr(getattr(env, "blockage_manager", None), "random", None)
    records = []
    for ep in range(1, episodes + 1):
        if seed is not None and blockage_rng is not None:
            blockage_rng.seed(int(seed) + ep)
        state = env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        info = {}
        while not done and steps < env.max_steps:
            action = fixed_agent.choose_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += float(reward)
            steps += 1
        records.append({
            "episode": ep,
            "total_reward": total_reward,
            "success": info.get("termination_reason") == "goal_reached",
            "steps": steps,
        })
    return records


def _adaptation_speed(records, window=15, target_success=0.60):
    """First episode where rolling success rate reaches target_success, or None."""
    if len(records) < window:
        return None
    for idx in range(window, len(records) + 1):
        chunk = records[idx - window : idx]
        if sum(r["success"] for r in chunk) / window >= target_success:
            return idx
    return None


def _summarize(records):
    return {
        "average_reward": mean(r["total_reward"] for r in records),
        "success_rate": sum(r["success"] for r in records) / len(records),
        "average_steps": mean(r["steps"] for r in records),
    }


def evaluate_online_vs_fixed(
    base_agent,
    pre_episodes=20,
    post_episodes=150,
    online_lr=0.25,
    online_epsilon=0.20,
    epsilon_decay=0.985,
    min_epsilon=0.02,
    seed=100,
    output_csv=None,
    output_plot=None,
    overwrite=False,
):
    """Evaluate OnlineRLAgent vs FixedPolicyAgent before and after an environment shift."""
    online_agent = OnlineRLAgent(
        base_agent,
        online_learning_rate=online_lr,
        online_epsilon=online_epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        seed=seed,
    )
    fixed_agent = FixedPolicyAgent(base_agent, seed=seed)

    # Phase 1: Pre-change baseline (standard Medium environment)
    pre_env_online = WarehouseEnv(difficulty="medium", seed=seed)
    pre_env_fixed = WarehouseEnv(difficulty="medium", seed=seed)
    pre_online = _run_fixed_episodes(FixedPolicyAgent(online_agent, seed=seed), pre_env_online, pre_episodes, seed)
    pre_fixed = _run_fixed_episodes(fixed_agent, pre_env_fixed, pre_episodes, seed)

    # Phase 2: Post-change shifted environment (new obstacles + extra dynamics)
    post_env_online = create_shifted_env(seed=seed + 1000)
    post_env_fixed = create_shifted_env(seed=seed + 1000)

    post_online = run_online_adaptation(
        online_agent, post_env_online, episodes=post_episodes, seed=seed + 1000
    )
    post_fixed = _run_fixed_episodes(
        fixed_agent, post_env_fixed, episodes=post_episodes, seed=seed + 1000
    )

    eval_window = min(30, post_episodes)
    summary_rows = [
        {
            "agent": "Online RL Agent",
            "pre_avg_reward": round(_summarize(pre_online)["average_reward"], 2),
            "pre_success_rate": round(_summarize(pre_online)["success_rate"], 4),
            "pre_avg_steps": round(_summarize(pre_online)["average_steps"], 2),
            "post_early_avg_reward": round(_summarize(post_online[:eval_window])["average_reward"], 2),
            "post_early_success_rate": round(_summarize(post_online[:eval_window])["success_rate"], 4),
            "post_late_avg_reward": round(_summarize(post_online[-eval_window:])["average_reward"], 2),
            "post_late_success_rate": round(_summarize(post_online[-eval_window:])["success_rate"], 4),
            "post_late_avg_steps": round(_summarize(post_online[-eval_window:])["average_steps"], 2),
            "post_overall_avg_reward": round(_summarize(post_online)["average_reward"], 2),
            "post_overall_success_rate": round(_summarize(post_online)["success_rate"], 4),
            "adaptation_episode_60pct": _adaptation_speed(post_online, window=15, target_success=0.60),
            "updates_applied": online_agent.updates_applied,
            "q_table_growth": len(online_agent.q_table) - online_agent.initial_state_count,
        },
        {
            "agent": "Fixed Policy Agent",
            "pre_avg_reward": round(_summarize(pre_fixed)["average_reward"], 2),
            "pre_success_rate": round(_summarize(pre_fixed)["success_rate"], 4),
            "pre_avg_steps": round(_summarize(pre_fixed)["average_steps"], 2),
            "post_early_avg_reward": round(_summarize(post_fixed[:eval_window])["average_reward"], 2),
            "post_early_success_rate": round(_summarize(post_fixed[:eval_window])["success_rate"], 4),
            "post_late_avg_reward": round(_summarize(post_fixed[-eval_window:])["average_reward"], 2),
            "post_late_success_rate": round(_summarize(post_fixed[-eval_window:])["success_rate"], 4),
            "post_late_avg_steps": round(_summarize(post_fixed[-eval_window:])["average_steps"], 2),
            "post_overall_avg_reward": round(_summarize(post_fixed)["average_reward"], 2),
            "post_overall_success_rate": round(_summarize(post_fixed)["success_rate"], 4),
            "adaptation_episode_60pct": _adaptation_speed(post_fixed, window=15, target_success=0.60),
            "updates_applied": 0,
            "q_table_growth": 0,
        },
    ]

    if output_csv:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "x"
        with csv_path.open(mode, newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    if output_plot:
        plot_path = Path(output_plot)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        if plot_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing plot: {plot_path}")

        def _rolling(vals, w=15):
            arr = np.asarray(vals, dtype=float)
            out = np.empty_like(arr)
            for i in range(len(arr)):
                out[i] = np.mean(arr[max(0, i - w + 1) : i + 1])
            return out

        online_rewards = [r["total_reward"] for r in pre_online] + [r["total_reward"] for r in post_online]
        fixed_rewards = [r["total_reward"] for r in pre_fixed] + [r["total_reward"] for r in post_fixed]
        online_succ = [float(r["success"]) for r in pre_online] + [float(r["success"]) for r in post_online]
        fixed_succ = [float(r["success"]) for r in pre_fixed] + [float(r["success"]) for r in post_fixed]
        xs = np.arange(1, len(online_rewards) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        try:
            axes[0].plot(xs, _rolling(online_rewards), label="Online RL Agent", linewidth=2)
            axes[0].plot(xs, _rolling(fixed_rewards), label="Fixed Policy Agent", linestyle="--", linewidth=2)
            axes[0].axvline(pre_episodes + 0.5, color="red", linestyle=":", label="Environment Change")
            axes[0].set(title="Rolling Average Reward (w=15)", xlabel="Episode", ylabel="Reward")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(xs, _rolling(online_succ), label="Online RL Agent", linewidth=2)
            axes[1].plot(xs, _rolling(fixed_succ), label="Fixed Policy Agent", linestyle="--", linewidth=2)
            axes[1].axvline(pre_episodes + 0.5, color="red", linestyle=":", label="Environment Change")
            axes[1].set(title="Rolling Success Rate (w=15)", xlabel="Episode", ylabel="Success Rate", ylim=(-0.05, 1.05))
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)

    return {
        "summary": summary_rows,
        "online_agent": online_agent,
        "fixed_agent": fixed_agent,
        "pre_online": pre_online,
        "post_online": post_online,
        "pre_fixed": pre_fixed,
        "post_fixed": post_fixed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare Online RL vs Fixed Policy under environmental change.")
    parser.add_argument("--base-model", default="models/q_learning_medium.pkl")
    parser.add_argument("--agent-type", default="q_learning", choices=("q_learning", "sarsa", "expected_sarsa"))
    parser.add_argument("--pre-episodes", type=int, default=20)
    parser.add_argument("--post-episodes", type=int, default=150)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output-csv", default="results/online_vs_fixed_comparison.csv")
    parser.add_argument("--output-plot", default="results/plots/online_adaptation.png")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    loaders = {
        "q_learning": QLearningAgent.load,
        "sarsa": SARSAAgent.load,
        "expected_sarsa": ExpectedSARSAAgent.load,
    }
    base_agent = loaders[args.agent_type](args.base_model)
    report = evaluate_online_vs_fixed(
        base_agent,
        pre_episodes=args.pre_episodes,
        post_episodes=args.post_episodes,
        seed=args.seed,
        output_csv=args.output_csv,
        output_plot=args.output_plot,
        overwrite=args.overwrite,
    )
    print("\nONLINE RL VS FIXED POLICY COMPARISON")
    print("=" * 90)
    for row in report["summary"]:
        print(
            f"{row['agent']:<20} | Pre SR: {row['pre_success_rate']:>5.1%} "
            f"| Post Early SR: {row['post_early_success_rate']:>5.1%} "
            f"| Post Late SR: {row['post_late_success_rate']:>5.1%} "
            f"| Post Late Rew: {row['post_late_avg_reward']:>7.2f} "
            f"| Updates: {row['updates_applied']}"
        )


if __name__ == "__main__":
    main()
