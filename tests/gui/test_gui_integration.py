"""Headless PySide6 GUI integration tests covering Core RL + All 5 Bonus Challenges."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from environment.actions import Action
from gui.main import WarehouseApp


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_gui_startup_render_manual_controls_and_accurate_telemetry(qapp):
    win = WarehouseApp(show_dialogs=False, enable_audio=False)
    try:
        # Render WarehouseView offscreen to verify paintEvent runs without errors
        pixmap = win.warehouse_view.grab()
        assert not pixmap.isNull() and pixmap.width() > 0

        # Static obstacle collision: (0,0) RIGHT hits (1,0) -> reward -10, collisions = 1
        win.perform_action(Action.RIGHT)
        assert win.collisions == 1
        assert win.last_reward == pytest.approx(-10.0)
        assert win.status_panel.reward.text() == "-10.00"

        # Valid progress move: (0,0) DOWN -> (0,1), last_reward = +1.0, total_reward = -9.0
        win.perform_action(Action.DOWN)
        assert win.state.robot_position == (0, 1)
        assert win.last_reward == pytest.approx(1.0)
        assert win.total_reward == pytest.approx(-9.0)
        # Verify Last Reward shows step reward (1.00), while Total Reward card shows -9.00
        assert win.status_panel.reward.text() == "1.00"
        assert win.performance_panel.reward_card.value_label.text() == "-9.00"

        # Pause / Resume / Reset
        win.pause_simulation()
        assert win.paused is True and win.status_panel.status.text() == "Paused"
        win.resume_simulation()
        assert win.paused is False
        win.reset_episode()
        assert win.state.robot_position == (0, 0)
        assert win.collisions == 0 and win.total_reward == 0.0
    finally:
        win.close()


@pytest.mark.parametrize(
    "agent_name",
    [
        "Q-Learning",
        "SARSA",
        "Expected SARSA",
        "Ensemble",
        "Online RL (Adaptive)",
        "Hierarchical RL (2-Level)",
        "Multi-Agent RL (2 Robots)",
    ],
)
def test_gui_loads_and_steps_every_trained_agent_mode(qapp, agent_name):
    win = WarehouseApp(show_dialogs=False, enable_audio=False)
    try:
        idx = win.agent_selector.selector.findText(agent_name)
        assert idx >= 0, f"{agent_name} not available in AgentSelector"
        win.agent_selector.selector.setCurrentIndex(idx)
        assert win.active_agent is not None

        win.step_once()
        win.step_once()
        env = win.multi_env if win.is_multi_agent_mode else win.env
        assert env.step_count >= 2
        if win.is_multi_agent_mode:
            assert len(win.state.other_robots) >= 1
        pixmap = win.warehouse_view.grab()
        assert not pixmap.isNull()
    finally:
        win.close()


def test_gui_adaptive_difficulty_and_voice_wav_command_integration(qapp):
    win = WarehouseApp(show_dialogs=False, enable_audio=False)
    try:
        # Switch to Adaptive Difficulty mode
        win.agent_selector.difficulty_selector.setCurrentText("Adaptive Difficulty")
        assert win.env.difficulty_controller is not None
        assert "Adaptive" in win.status_panel.difficulty.text()

        # Test real WAV voice command through MFCC + GMM-HMM -> moves robot DOWN to (0, 1)
        wav_down = Path("data/voice_commands/down/down_01.wav")
        if wav_down.is_file() and Path("models/voice_gmm_hmm.pkl").is_file():
            win.handle_voice_toggle(True)
            win.handle_voice_sample_wav(str(wav_down))
            assert win.state.robot_position == (0, 1)
            assert len(win.speech_feedback.spoken_history) >= 1
    finally:
        win.close()
