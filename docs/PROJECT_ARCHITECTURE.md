# Project Architecture

This document summarizes the modular architecture of **Intelligent Warehouse Robot Navigation Using Reinforcement Learning** on branch `complete/core-and-all-bonuses`.

## Layered Architecture
1. **Environment Layer (`environment/`):**
   - `config.py`: Shared 12×12 grid constants, 42 static obstacles, 6 shelves, reward values, dynamic obstacle paths, blockage probabilities, and adaptive difficulty levels.
   - `grid.py`, `actions.py`, `transition.py`, `reward.py`, `terminal_conditions.py`, `state.py`: Core MDP mechanics and multi-robot move conflict resolution (`resolve_robot_moves`).
   - `battery.py`, `charging_station.py`, `moving_obstacles.py`, `random_events.py`, `adaptive_difficulty.py`: Dynamic environment layer + Bonus 4 adaptive difficulty controller.
   - `warehouse_env.py`: Unified `WarehouseEnv` exposing `reset()`, `step(action)`, `render()`, and adaptive difficulty hooks.
2. **RL Agents Layer (`agents/`):**
   - Core single-agent tabular RL: `q_learning.py`, `sarsa.py`, `expected_sarsa.py`.
   - Core Ensemble: `agents/ensemble/ensemble_agent.py` + `q_value_averaging.py`.
   - Bonus 2 Multi-Agent RL: `agents/multi_agent/{multi_agent_env,multi_agent_controller,shared_rewards,task_allocation}.py`.
   - Bonus 3 Online RL: `agents/online/{online_agent,fixed_policy_agent}.py`.
   - Bonus 5 Hierarchical RL: `agents/hierarchical/{subgoals,high_level_agent,low_level_agent,hierarchical_agent}.py`.
3. **Voice ML Layer (`voice/` — Bonus 1):**
   - `audio_preprocessing.py` → `mfcc_extractor.py` → `gmm_hmm_recognizer.py` → `voice_command_handler.py` ↔ `speech_feedback.py`.
4. **Training & Evaluation Layer (`training/`, `evaluation/`):**
   - Reproducible training CLIs, greedy non-mutating evaluation (`evaluate_agents.py`), fair comparison (`compare_algorithms.py`, `evaluate_ensemble.py`), convergence analysis, matplotlib learning curves, and bonus evaluators.
5. **Presentation Layer (`gui/`):**
   - PySide6 desktop simulator (`gui/main.py`) connecting `WarehouseView`, `StatusPanel`, `AgentSelector`, `PerformancePanel`, `VoiceControls`, and `WelcomeDialog` to all core and bonus agents.
