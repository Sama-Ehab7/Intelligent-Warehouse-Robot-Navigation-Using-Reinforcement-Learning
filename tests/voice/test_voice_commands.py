"""Integration tests connecting MFCC + GMM-HMM voice commands to WarehouseEnv and TTS feedback."""

from pathlib import Path
import numpy as np

from environment.actions import Action
from environment.warehouse_env import WarehouseEnv
from voice.command_manager import _synthesize_formant_fallback, generate_command_dataset
from voice.gmm_hmm_recognizer import GMMHMMCommandRecognizer
from voice.speech_feedback import SpeechFeedbackManager
from voice.voice_command_handler import VoiceCommandHandler


def test_voice_commands_drive_warehouse_env_and_spoken_feedback(tmp_path):
    subset = {
        "down": "move down",
        "right": "move right",
        "recharge": "recharge battery",
        "reset": "reset episode",
        "status": "robot status",
        "battery": "battery level",
        "sarsa": "select sarsa",
    }
    data_dir = tmp_path / "cmds"
    generate_command_dataset(data_dir, commands=subset, samples_per_command=4, use_sapi_tts=False, seed=7)
    rec = GMMHMMCommandRecognizer(n_states=4, n_mixtures=2, n_iter=8, seed=7).fit_from_directory(data_dir)

    env = WarehouseEnv(enable_dynamics=False, seed=7)
    state_box = {"state": env.reset(), "agent": "Manual Control"}
    feedback = SpeechFeedbackManager(enabled=True, speak_audio=False)

    def perform_action(action):
        st, rew, done, info = env.step(action)
        state_box["state"] = st
        feedback.announce_step_event(st, info, rew, done, agent_name=state_box["agent"])

    def reset_episode():
        state_box["state"] = env.reset()

    def select_agent(name):
        state_box["agent"] = name

    handler = VoiceCommandHandler(
        recognizer=rec,
        feedback=feedback,
        callbacks={
            "perform_action": perform_action,
            "reset_episode": reset_episode,
            "select_agent": select_agent,
            "report_status": lambda: feedback.announce_status(state_box["state"], env, state_box["agent"]),
            "report_battery": lambda: feedback.announce_battery(env),
        },
    )
    handler.set_enabled(True)

    # 1. Move down via actual WAV audio -> robot moves from (0,0) to (0,1)
    r_down = handler.process_wav_file(data_dir / "down" / "down_01.wav")
    assert r_down["recognized"] is True
    assert r_down["command"] == "down"
    assert r_down["executed"] is True
    assert state_box["state"].robot_position == (0, 1)

    # 2. Request battery status via audio
    r_batt = handler.process_wav_file(data_dir / "battery" / "battery_01.wav")
    assert r_batt["command"] == "battery" and r_batt["executed"] is True
    assert any("Battery" in m for m in feedback.spoken_history)

    # 3. Select SARSA agent via audio
    r_sarsa = handler.process_wav_file(data_dir / "sarsa" / "sarsa_01.wav")
    assert r_sarsa["command"] == "sarsa" and state_box["agent"] == "SARSA"

    # 4. Trigger static obstacle collision feedback & delivery feedback
    env.robot_position = (0, 0)
    perform_action(Action.RIGHT)  # hits static obstacle (1, 0)
    assert any("Static obstacle" in m for m in feedback.spoken_history)

    env.robot_position = (10, 11)
    perform_action(Action.RIGHT)  # reaches goal (11, 11)
    assert any("Delivery completed successfully" in m for m in feedback.spoken_history)

    # 5. Reset via voice audio
    r_reset = handler.process_wav_file(data_dir / "reset" / "reset_01.wav")
    assert r_reset["command"] == "reset" and state_box["state"].robot_position == (0, 0)

    # 6. Unknown / silent audio rejected safely
    r_unk = handler.process_audio(np.zeros(4000, dtype=np.float32))
    assert r_unk["recognized"] is False and r_unk["executed"] is False
    assert any("not recognized" in m for m in feedback.spoken_history)


def test_trained_repository_voice_model_if_present():
    model_path = Path("models/voice_gmm_hmm.pkl")
    if model_path.is_file():
        rec = GMMHMMCommandRecognizer.load(model_path)
        assert len(rec.commands) >= 10
        sample = Path("data/voice_commands/start/start_01.wav")
        if sample.is_file():
            res = rec.recognize_wav(sample)
            assert res["recognized"] is True and res["command"] == "start"
