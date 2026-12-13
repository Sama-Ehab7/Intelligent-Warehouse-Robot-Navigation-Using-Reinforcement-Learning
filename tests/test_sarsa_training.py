import csv
from pathlib import Path

import pytest

from agents.sarsa import SARSAAgent
from training.train_sarsa import train_sarsa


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


def test_short_training_saves_loadable_model_and_actual_episode_log(temp_dir):
    model = temp_dir / "model.pkl"
    log = temp_dir / "sarsa.csv"
    agent, episodes = train_sarsa(
        episodes=2, seed=17, difficulty="easy", max_steps=3,
        model_path=model, log_path=log,
    )
    assert len(episodes) == 2
    assert len(agent.q_table) > 0
    assert isinstance(SARSAAgent.load(model), SARSAAgent)
    with log.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert {"total_reward", "steps", "success", "epsilon", "terminal_reason"}.issubset(rows[0])


def test_training_refuses_existing_artifacts_before_training(temp_dir):
    model, log = temp_dir / "model.pkl", temp_dir / "log.csv"
    model.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        train_sarsa(episodes=1, model_path=model, log_path=log)
    assert model.read_bytes() == b"keep"
    assert not log.exists()
