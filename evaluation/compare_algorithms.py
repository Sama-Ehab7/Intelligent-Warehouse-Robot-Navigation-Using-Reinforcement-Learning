"""Fair evaluation and safe CSV output for available algorithm instances."""

import csv
import argparse
from pathlib import Path

from evaluation.evaluate_agents import evaluate_agent
from environment.warehouse_env import WarehouseEnv


def compare_agents(agents, env_factory, episodes=20, seed=None, output_path=None):
    """Evaluate supplied agents under freshly constructed equivalent envs.

    Missing agents are omitted and listed in ``unavailable``; no metrics are
    synthesized. Existing output files are never overwritten.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    results, unavailable = [], []
    for name, agent in agents.items():
        if agent is None:
            unavailable.append(name)
            continue
        env = env_factory()
        metrics = evaluate_agent(agent, env, episodes=episodes, seed=seed)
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
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    return {"results": results, "unavailable": unavailable}


def main(argv=None):
    """Load available project agents and compare; unavailable models stay absent."""
    parser = argparse.ArgumentParser(description="Evaluate available warehouse agents")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="medium")
    parser.add_argument("--q-learning-model", default="models/q_learning.pkl")
    parser.add_argument("--sarsa-model", default="models/sarsa.pkl")
    parser.add_argument("--expected-sarsa-model", default="models/expected_sarsa.pkl")
    parser.add_argument("--output", default="results/comparison_results.csv")
    args = parser.parse_args(argv)
    from agents.q_learning import QLearningAgent
    from agents.sarsa import SARSAAgent

    agents, unavailable = {}, []
    for name, path, loader in (
        ("Q-Learning", args.q_learning_model, QLearningAgent.load),
        ("SARSA", args.sarsa_model, SARSAAgent.load),
    ):
        try:
            agents[name] = loader(path)
        except Exception as exc:
            unavailable.append(f"{name}: {path} unavailable ({exc})")
    # Expected SARSA's implementation belongs to Person 4 and is not in this repository.
    unavailable.append(f"Expected SARSA: implementation/model unavailable ({args.expected_sarsa_model})")
    env_factory = lambda: WarehouseEnv(difficulty=args.difficulty, seed=args.seed)
    report = compare_agents(agents, env_factory, args.episodes, args.seed, args.output)
    unavailable.extend(report["unavailable"])
    for message in unavailable:
        print(f"Unavailable: {message}")
    if report["results"]:
        print(f"Wrote {len(report['results'])} actual evaluation rows to {args.output}")
    else:
        print("No agents with loadable models; no comparison file was written.")


if __name__ == "__main__":
    main()
