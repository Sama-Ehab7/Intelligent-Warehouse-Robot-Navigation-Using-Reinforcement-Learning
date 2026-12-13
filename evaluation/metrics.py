"""Metric calculations shared by evaluation and algorithm comparison."""

from statistics import mean


def summarize_episodes(episodes):
    """Summarize episode dictionaries with reward, steps, success and reason."""
    episodes = list(episodes)
    if not episodes:
        raise ValueError("At least one episode is required")
    rewards = [float(row["total_reward"]) for row in episodes]
    steps = [int(row["steps"]) for row in episodes]
    successes = [bool(row["success"]) for row in episodes]
    n = len(episodes)
    return {
        "average_reward": mean(rewards),
        "success_rate": sum(successes) / n,
        "average_steps": mean(steps),
        "failure_rate": sum(not value for value in successes) / n,
        "episodes": n,
        "episode_results": episodes,
    }
