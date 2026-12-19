"""Unit and integration tests for Adaptive Multi-Agent RL (Bonus Challenge 2)."""

import pytest

from agents.multi_agent import MultiAgentController, MultiAgentWarehouseEnv, TaskAllocator
from environment.actions import Action
from environment.config import ROBOT_COLLISION_PENALTY
from evaluation.evaluate_multi_agent import evaluate_multi_agent
from training.train_multi_agent import train_multi_agent


def test_multi_agent_env_simultaneous_actions_and_observations():
    env = MultiAgentWarehouseEnv(num_agents=2, enable_dynamics=False, seed=1)
    obs = env.reset()
    assert set(obs.keys()) == {"robot_0", "robot_1"}
    assert obs["robot_0"].robot_position == (0, 0)
    assert obs["robot_1"].robot_position == (11, 0)
    assert (11, 0) in obs["robot_0"].other_robots
    assert (0, 0) in obs["robot_1"].other_robots

    next_obs, rewards, agent_dones, done, info = env.step({"robot_0": Action.DOWN, "robot_1": Action.DOWN})
    assert next_obs["robot_0"].robot_position == (0, 1)
    assert next_obs["robot_1"].robot_position == (11, 1)
    assert done is False
    assert info["batteries"]["robot_0"] == 99
    assert info["batteries"]["robot_1"] == 99


def test_same_target_conflict_resolution_and_collision_penalty():
    # Both robots try to move into (2, 1) simultaneously.
    env = MultiAgentWarehouseEnv(
        num_agents=2,
        starts=((1, 1), (3, 1)),
        goals=((11, 11), (0, 11)),
        enable_dynamics=False,
        seed=2,
    )
    env.reset()
    obs, rewards, _, _, info = env.step({"robot_0": Action.RIGHT, "robot_1": Action.LEFT})
    # Robot 0 wins (2, 1); Robot 1 stays at (3, 1) with robot collision penalty.
    assert obs["robot_0"].robot_position == (2, 1)
    assert obs["robot_1"].robot_position == (3, 1)
    assert info["collisions"]["robot_1"] == "robot"
    assert rewards["robot_1"] == ROBOT_COLLISION_PENALTY
    assert info["robot_collisions_total"] == 1


def test_head_on_swap_conflict_prevented():
    # Adjacent robots attempt to swap cells (1, 1) <-> (2, 1).
    env = MultiAgentWarehouseEnv(
        num_agents=2,
        starts=((1, 1), (2, 1)),
        goals=((11, 11), (0, 11)),
        enable_dynamics=False,
        seed=3,
    )
    env.reset()
    obs, rewards, _, _, info = env.step({"robot_0": Action.RIGHT, "robot_1": Action.LEFT})
    assert obs["robot_0"].robot_position == (1, 1)
    assert obs["robot_1"].robot_position == (2, 1)
    assert info["collisions"]["robot_0"] == "robot"
    assert info["collisions"]["robot_1"] == "robot"
    assert rewards["robot_0"] == ROBOT_COLLISION_PENALTY
    assert rewards["robot_1"] == ROBOT_COLLISION_PENALTY


def test_cooperative_team_completion_and_competitive_mode():
    # Cooperative: both reach distinct goals -> team bonus + all_goals_reached.
    coop = MultiAgentWarehouseEnv(
        num_agents=2,
        starts=((10, 11), (1, 11)),
        goals=((11, 11), (0, 11)),
        mode="cooperative",
        enable_dynamics=False,
    )
    coop.reset()
    _, rewards, agent_dones, done, info = coop.step({"robot_0": Action.RIGHT, "robot_1": Action.LEFT})
    assert done is True
    assert info["termination_reason"] == "all_goals_reached"
    assert all(agent_dones.values())
    assert rewards["robot_0"] >= 150.0  # 100 goal + 50 team bonus
    assert rewards["robot_1"] >= 150.0

    # Competitive: robot_0 reaches shared goal first.
    comp = MultiAgentWarehouseEnv(
        num_agents=2,
        starts=((10, 11), (0, 1)),
        goals=((11, 11), (11, 11)),
        mode="competitive",
        enable_dynamics=False,
    )
    comp.reset()
    _, c_rewards, _, c_done, c_info = comp.step({"robot_0": Action.RIGHT, "robot_1": Action.WAIT})
    assert c_done is True
    assert c_info["termination_reason"] == "winner_reached_goal"
    assert c_rewards["robot_0"] > c_rewards["robot_1"]


def test_task_allocator_assigns_nearest_distinct_goals():
    allocator = TaskAllocator([(11, 11), (0, 11)])
    assigned = allocator.assign({"robot_0": (1, 10), "robot_1": (10, 10)})
    assert assigned["robot_0"] == (0, 11)
    assert assigned["robot_1"] == (11, 11)


def test_multi_agent_reproducibility_training_save_load_and_eval(tmp_path):
    m1, l1 = tmp_path / "ma1.pkl", tmp_path / "ma1.csv"
    m2, l2 = tmp_path / "ma2.pkl", tmp_path / "ma2.csv"
    c1, r1 = train_multi_agent(episodes=15, difficulty="easy", seed=19, model_path=m1, log_path=l1)
    c2, r2 = train_multi_agent(episodes=15, difficulty="easy", seed=19, model_path=m2, log_path=l2)
    assert r1 == r2
    assert len(c1.q_tables["robot_0"]) > 0 and len(c1.q_tables["robot_1"]) > 0

    reloaded = MultiAgentController.load(m1)
    metrics = evaluate_multi_agent(reloaded, MultiAgentWarehouseEnv(difficulty="easy", seed=19), episodes=5, seed=19)
    assert metrics["episodes"] == 5
    assert 0.0 <= metrics["team_success_rate"] <= 1.0
