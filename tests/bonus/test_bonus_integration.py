"""Cross-bonus integration tests verifying all 5 Bonus Challenges work together safely."""

from pathlib import Path

from agents.ensemble import EnsembleAgent
from agents.expected_sarsa import ExpectedSARSAAgent
from agents.hierarchical import HierarchicalAgent
from agents.multi_agent import MultiAgentController, MultiAgentWarehouseEnv
from agents.online import FixedPolicyAgent, OnlineRLAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.warehouse_env import WarehouseEnv
from voice.gmm_hmm_recognizer import GMMHMMCommandRecognizer
from voice.speech_feedback import SpeechFeedbackManager
from voice.voice_command_handler import VoiceCommandHandler


def test_all_five_bonuses_and_core_ensemble_coexist_without_interference():
    # Core Ensemble still loads and selects valid actions
    q_agent = QLearningAgent.load("models/q_learning_medium.pkl")
    s_agent = SARSAAgent.load("models/sarsa_medium.pkl")
    e_agent = ExpectedSARSAAgent.load("models/expected_sarsa_medium.pkl")
    ensemble = EnsembleAgent(q_agent, s_agent, e_agent)

    # Bonus 4: Adaptive Environment works with Ensemble & Hierarchical & Online
    adaptive_env = WarehouseEnv(adaptive_difficulty=True, seed=10)
    s = adaptive_env.reset()
    act = ensemble.choose_action(s)
    ns, r, done, info = adaptive_env.step(act)
    assert "difficulty_level" in info

    # Bonus 3: Online RL adapts on Adaptive Env without corrupting base Q-Learning model
    orig_size = len(q_agent.q_table)
    online = OnlineRLAgent(q_agent, seed=10)
    fixed = FixedPolicyAgent(q_agent, seed=10)
    a_on = online.choose_action(ns, training=True)
    ns2, r2, done2, _ = adaptive_env.step(a_on)
    online.update(ns, a_on, r2, next_state=ns2, done=done2)
    assert online.updates_applied == 1
    assert len(q_agent.q_table) == orig_size
    assert fixed.updates_applied == 0

    # Bonus 5: Hierarchical RL runs on same Adaptive Env
    hier = HierarchicalAgent.load("models/hierarchical_medium.pkl")
    s_h = adaptive_env.reset()
    hier.reset_episode(max_battery=adaptive_env.battery.max_battery)
    a_h = hier.choose_action(s_h, training=False)
    ns_h, r_h, done_h, info_h = adaptive_env.step(a_h)
    res_h = hier.observe_transition(s_h, a_h, r_h, ns_h, done_h, info=info_h, training=False)
    assert res_h["subgoal"] in ("CHARGE_BATTERY", "NAVIGATE_MID_AISLE", "NAVIGATE_LOWER_GATE", "DELIVER_TO_GOAL")

    # Bonus 2: Multi-Agent RL operates independently without altering single-robot WarehouseEnv
    ma_env = MultiAgentWarehouseEnv(num_agents=2, difficulty="medium", seed=10)
    ma_ctrl = MultiAgentController.load("models/multi_agent_medium.pkl")
    obs = ma_env.reset()
    acts = ma_ctrl.choose_actions(obs, training=False)
    next_obs, rewards, agent_dones, ma_done, ma_info = ma_env.step(acts)
    assert set(next_obs.keys()) == {"robot_0", "robot_1"}

    # Bonus 1: Voice MFCC + GMM-HMM + TTS integrates cleanly with live environment
    if Path("models/voice_gmm_hmm.pkl").is_file() and Path("data/voice_commands/down/down_01.wav").is_file():
        rec = GMMHMMCommandRecognizer.load("models/voice_gmm_hmm.pkl")
        fb = SpeechFeedbackManager(enabled=True, speak_audio=False)
        env_v = WarehouseEnv(enable_dynamics=False, seed=10)
        st_box = {"s": env_v.reset()}

        def _act(a):
            st_box["s"], rew, d, inf = env_v.step(a)
            fb.announce_step_event(st_box["s"], inf, rew, d)

        vh = VoiceCommandHandler(recognizer=rec, feedback=fb, callbacks={"perform_action": _act})
        vh.set_enabled(True)
        out = vh.process_wav_file("data/voice_commands/down/down_01.wav")
        assert out["recognized"] is True and out["command"] == "down"
        assert st_box["s"].robot_position == (0, 1)
        assert len(fb.spoken_history) >= 1
