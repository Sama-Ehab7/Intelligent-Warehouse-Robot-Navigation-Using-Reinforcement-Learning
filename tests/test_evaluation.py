import csv
from pathlib import Path

import numpy as np
import pytest

from environment.actions import Action
from agents.q_learning import QLearningAgent
from evaluation.compare_algorithms import compare_agents
from evaluation.evaluate_agents import evaluate_agent
from evaluation.learning_curves import (
    plot_learning_curves, plot_reward_comparison, plot_success_rate_comparison,
)
from evaluation.metrics import summarize_episodes


@pytest.fixture
def temp_dir():
    directory = Path(__file__).parent / "_person3_test_artifacts"
    directory.mkdir()
    try:
        yield directory
    finally:
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()


class State:
    def __init__(self, terminal=False):
        self.terminal = terminal

    def to_key(self):
        return (self.terminal,)

    def is_goal_reached(self):
        return self.terminal


class ScriptedEnv:
    max_steps = 2
    current_difficulty = 0

    def __init__(self, reason="goal_reached"):
        self.reason = reason
        self.calls = 0

    def reset(self):
        self.calls = 0
        return State()

    def step(self, action):
        assert action in list(Action)
        self.calls += 1
        done = self.reason == "goal_reached" or self.calls == 2
        return State(self.reason == "goal_reached" and done), 4, done, {
            "step_count": self.calls,
            "termination_reason": self.reason if done else None,
            "battery_level": 10,
        }


class CountingAgent:
    actions = list(Action)

    def __init__(self):
        self.q_table = {("keep",): np.ones(6)}
        self.epsilon = 0.7
        self.update_calls = 0

    def get_q_values(self, state):
        return np.zeros(6)


def test_metrics_definitions():
    result = summarize_episodes([
        {"total_reward": 10, "steps": 2, "success": True},
        {"total_reward": -2, "steps": 4, "success": False},
    ])
    assert result["average_reward"] == 4
    assert result["success_rate"] == 0.5
    assert result["average_steps"] == 3
    assert result["failure_rate"] == 0.5


@pytest.mark.parametrize("reason,success,steps", [
    ("goal_reached", 1.0, 1), ("battery_depleted", 0.0, 2),
])
def test_evaluation_terminal_reasons_and_no_agent_mutation(reason, success, steps):
    agent = CountingAgent()
    before = {key: value.copy() for key, value in agent.q_table.items()}
    result = evaluate_agent(agent, ScriptedEnv(reason), episodes=2, seed=8)
    assert result["success_rate"] == success
    assert result["failure_rate"] == 1 - success
    assert result["average_steps"] == steps
    assert agent.epsilon == 0.7 and agent.update_calls == 0
    assert agent.q_table.keys() == before.keys()
    np.testing.assert_array_equal(agent.q_table[("keep",)], before[("keep",)])


def test_evaluation_restores_existing_q_learning_table():
    agent = QLearningAgent(epsilon=0)
    agent.q_table[("known",)] = np.arange(len(Action), dtype=float)
    table_object = agent.q_table
    result = evaluate_agent(agent, ScriptedEnv(), episodes=1)
    assert result["success_rate"] == 1
    assert agent.q_table is table_object
    assert list(agent.q_table) == [("known",)]


def test_comparison_skips_unavailable_and_protects_existing_output(temp_dir):
    path = temp_dir / "comparison.csv"
    results = compare_agents({"Test": CountingAgent(), "Missing": None},
                             ScriptedEnv, episodes=2, seed=4, output_path=path)
    assert results["unavailable"] == ["Missing"]
    assert len(results["results"]) == 1
    with path.open(newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["agent"] == "Test"
    with pytest.raises(FileExistsError):
        compare_agents({"Test": CountingAgent()}, ScriptedEnv, output_path=path)


def test_plots_use_supplied_real_csv_and_results(temp_dir):
    log = temp_dir / "train.csv"
    log.write_text("episode,total_reward\n1,2\n2,5\n", encoding="utf-8")
    curve, reward, success = (temp_dir / name for name in ("curve.png", "reward.png", "success.png"))
    plot_learning_curves({"SARSA": log}, curve)
    rows = [{"agent": "SARSA", "average_reward": 3.5, "success_rate": 0.5}]
    plot_reward_comparison(rows, reward)
    plot_success_rate_comparison(rows, success)
    assert all(path.exists() and path.stat().st_size > 0 for path in (curve, reward, success))


def test_empty_or_malformed_inputs_fail(temp_dir):
    with pytest.raises(ValueError, match="At least one episode"):
        summarize_episodes([])
    bad = temp_dir / "bad.csv"
    bad.write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no episode"):
        plot_learning_curves({"bad": bad}, temp_dir / "bad.png")
