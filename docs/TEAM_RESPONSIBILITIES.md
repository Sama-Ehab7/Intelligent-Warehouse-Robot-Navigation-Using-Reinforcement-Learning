# Team Responsibilities and Hand-off

| Person | Work | Status |
|---|---|---|
| 1 | Core environment (grid, actions, state, transition, reward, terminal conditions, tests) | Done |
| 2 | Dynamic environment (battery, charging, moving obstacles, temporary blockages, state/reward/terminal integration) + Bonus 4 Adaptive Environment + multi-agent hooks | Done |
| 3 | RL algorithms, ensemble, online RL, hierarchical RL, training, evaluation | To do |
| 4 | GUI, voice system, multi-agent RL (with Person 3) | To do |

Read `docs/DYNAMIC_ENVIRONMENT_CONTRACT.md` before starting: it describes the state, rewards, terminal conditions, difficulty levels and multi-agent hooks.

## Person 3 - files to work on
* `agents/q_learning.py` (already has a basic Q-learning agent; also `agents/algorithms/q_learning.py` placeholder)
* `agents/sarsa.py`, `agents/expected_sarsa.py` (+ `agents/algorithms/` placeholders)
* `agents/base_agent.py`
* `agents/ensemble/` (`ensemble_agent.py`, `majority_voting.py`, `q_value_averaging.py`)
* `agents/online/` (`online_agent.py`, `fixed_policy_agent.py`)
* `agents/hierarchical/` (`hierarchical_agent.py`, `high_level_agent.py`, `low_level_agent.py`, `subgoals.py`)
* `training/train_*.py`
* `evaluation/` (`metrics.py`, `evaluate_agents.py`, `compare_algorithms.py`, `learning_curves.py`, `evaluate_ensemble.py`, `evaluate_online.py`, `evaluate_hierarchical.py`)
* `tests/agents/` and `docs/algorithms/`, `docs/bonus/ONLINE_RL.md`, `docs/bonus/HIERARCHICAL_RL.md`

Notes: use `state.to_key()` (try `battery_bucket_size=10` if the Q-table is too big); compare algorithms with a fixed difficulty and `seed`; the old `agents/` root files and `agents/algorithms|ensemble|online|hierarchical|multi_agent` placeholders overlap (e.g. `agents/ensemble.py` and `agents/ensemble/`): agree on one layout before writing code.

## Person 4 - files to work on
* `gui/` (`main.py`, `warehouse_view.py`, `components/robot_visual.py`, `components/status_panel.py`, `performance_panel.py`, `agent_selector.py`, `voice_controls.py`)
* `voice/` (`mfcc_extractor.py`, `audio_preprocessing.py`, `gmm_hmm_recognizer.py`, `voice_command_handler.py`, `command_manager.py`, `speech_feedback.py`)
* `agents/multi_agent/` (`multi_agent_env.py`, `multi_agent_controller.py`, `task_allocation.py`, `shared_rewards.py`) together with Person 3; `training/train_multi_agent.py`, `evaluation/evaluate_multi_agent.py`
* `tests/gui/`, `tests/voice/`, `tests/agents/test_multi_agent.py`, `docs/bonus/VOICE_SYSTEM.md`, `docs/bonus/MULTI_AGENT_RL.md`

Notes: GUI colours for cell ids 5 (charger), 6 (moving obstacle), 7 (blockage) are still to be chosen; `main.py` in the project root only draws the static grid. Multi-agent: see section 13 of the contract (`set_other_robot_positions`, `resolve_robot_moves`).
