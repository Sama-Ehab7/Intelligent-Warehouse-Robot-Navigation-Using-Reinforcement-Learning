# Intelligent Warehouse Robot Navigation Using Reinforcement Learning

Course project for **Supervised and Unsupervised Learning** (Intelligent Autonomous Systems).

An autonomous warehouse robot learns sequential navigation policies in a 12×12 dynamic grid warehouse containing static obstacles, shelves, moving obstacles, random temporary aisle blockages, limited battery, and a charging station. The project implements **all Core Requirements** (three independent RL algorithms, Q-value averaging Ensemble, evaluation suite, and a full 2D PySide6 GUI) plus **all five Bonus Challenges** (Voice MFCC + GMM-HMM + TTS, Multi-Agent RL, Online RL vs. Fixed Policy, Adaptive Environment, and Two-Level Hierarchical RL).

---

## 1. Architecture Overview

| Directory | Responsibility |
|---|---|
| `environment/` | 12×12 grid (`grid.py`), actions (`actions.py`), state (`state.py`), transitions & multi-robot conflict resolver (`transition.py`), distance-shaped rewards (`reward.py`), battery (`battery.py`), charging station (`charging_station.py`), moving obstacles (`moving_obstacles.py`), temporary blockages (`random_events.py`), adaptive difficulty (`adaptive_difficulty.py`), unified `WarehouseEnv` (`warehouse_env.py`). |
| `agents/` | Core tabular RL: `q_learning.py`, `sarsa.py`, `expected_sarsa.py`. Ensemble: `agents/ensemble/`. Bonus RL packages: `agents/online/`, `agents/hierarchical/`, `agents/multi_agent/`. |
| `voice/` | Bonus 1 traditional ML speech pipeline: `audio_preprocessing.py`, `mfcc_extractor.py`, `gmm_hmm_recognizer.py`, `command_manager.py`, `voice_command_handler.py`, `speech_feedback.py`. |
| `training/` | Reproducible training scripts for Q-Learning, SARSA, Expected SARSA, Online RL, Hierarchical RL, and Multi-Agent RL. |
| `evaluation/` | Greedy evaluation (`evaluate_agents.py`), algorithm & ensemble comparisons (`compare_algorithms.py`, `evaluate_ensemble.py`), convergence analysis (`convergence_analysis.py`), plots (`learning_curves.py`), plus bonus evaluators (`evaluate_online.py`, `evaluate_hierarchical.py`, `evaluate_multi_agent.py`). |
| `gui/` | PySide6 2D interactive simulator (`gui/main.py`, `warehouse_view.py`, `welcome_dialog.py`, `agent_selector.py`, `performance_panel.py`, `voice_controls.py`, `components/status_panel.py`, `components/robot_visual.py`). |
| `models/` | Saved trained models for Q-Learning, SARSA, Expected SARSA, Online RL, Hierarchical RL, Multi-Agent RL, and Voice GMM-HMM. |
| `data/voice_commands/` | Reproducible 90-file WAV command dataset across 15 predefined commands. |
| `results/` | Evaluation CSVs and matplotlib plots (`results/plots/`). |
| `tests/` | Complete automated `pytest` suite covering environment, agents, ensemble, evaluation, all 5 bonuses, cross-bonus integration, and headless PySide6 GUI. |

---

## 2. Environment Design (State, Action, Reward, Termination)

- **Grid:** 12×12 matrix (`environment/config.py`), Start `(0, 0)`, Goal `(11, 11)`, **42 static obstacles** (including top and left perimeter barriers to prevent trivial boundary hugging), **6 shelves**, Charging Station at `(0, 1)`, `MAX_STEPS = 200`.
- **Dynamic Features:**
  1. **Limited Battery & Charging Station:** `MAX_BATTERY = 100` (Hard: `60`), movement & `WAIT` cost `1` unit; `RECHARGE` at `(0, 1)` restores full battery (`0` cost).
  2. **Moving Obstacles:** Cyclic paths (`1` on Medium, `3` on Hard); never overlap static obstacles, robots, goal, or blockages.
  3. **Random Temporary Blockages:** Stochastic aisle blockages (`probability=0.05`, `duration=5` on Medium; `0.10`/`7` on Hard) avoiding protected cells.
- **State Space (`WarehouseState.to_key()`):**
  6-tuple `(robot_position, goal_position, battery_bucket, sorted_moving_obstacles, sorted_temporary_blockages, moving_obstacle_indices)` (+ 7th element `sorted_other_robots` when peer robots are present).
- **Action Space (`environment/actions.py`):**
  `UP=0`, `DOWN=1`, `LEFT=2`, `RIGHT=3`, `WAIT=4`, `RECHARGE=5`.
- **Reward Function (`environment/reward.py` & `warehouse_env.py`):**
  - Goal reached: `+100`
  - Valid movement toward goal (Manhattan progress): `STEP_PENALTY (-1) + PROGRESS_REWARD (+2) = +1`
  - Valid movement away from goal (regression): `STEP_PENALTY (-1) + REGRESSION_PENALTY (-2) = -3`
  - Static obstacle / shelf / boundary / moving obstacle / blockage / robot collision: `-10`
  - `WAIT`: `-2`
  - `RECHARGE` at station (non-full): `0`; at station (full): `-2`; away from station: `-5`
  - Battery depleted before goal: `-50` (added to step reward)
- **Termination Priority:** `goal_reached` > `battery_depleted` > `max_steps_reached`.

---

## 3. Core RL Algorithms & Ensemble Strategy

1. **Q-Learning (`agents/q_learning.py`):** Off-policy TD control updating toward $r + \gamma \max_{a'} Q(s', a')$ with seeded epsilon-greedy exploration and random tie-breaking.
2. **SARSA (`agents/sarsa.py`):** On-policy TD control updating toward $r + \gamma Q(s', a')$ using the sampled next action, with versioned overwrite-safe persistence.
3. **Expected SARSA (`agents/expected_sarsa.py`):** On-policy TD control updating toward $r + \gamma \sum_{a'} \pi(a'\mid s') Q(s', a')$ under the $\epsilon$-greedy policy.
4. **Ensemble Agent (`agents/ensemble/ensemble_agent.py`):** Combines trained Q-Learning, SARSA, and Expected SARSA via **arithmetic Q-value averaging** (`q_value_averaging.py`), validates shared 6-action ordering and finiteness, and selects $\arg\max_a \bar{Q}(s, a)$ (deterministic lowest action ID on exact ties).

---

## 4. Bonus Challenges

### Bonus 1 — Voice-Enabled Intelligent System (`voice/`)
- **MFCC Extraction (`voice/mfcc_extractor.py`):** Pre-emphasis ($\alpha=0.97$), VAD silence trimming, 25 ms Hamming frames (10 ms hop), 512-pt FFT power spectrum, 26-band Mel filterbank, log energies, orthonormal DCT-II (`13` MFCCs) + Cepstral Mean Normalization + `13` $\Delta$ dynamic coefficients (`26`-dim frames).
- **GMM-HMM Acoustic Models (`voice/gmm_hmm_recognizer.py`):** Continuous diagonal-covariance $M$-component GMM emissions inside $N$-state left-to-right Bakis HMMs trained via log-space **Baum-Welch EM** (Forward-Backward), decoded with exact Forward log-likelihood & Viterbi decoding, plus likelihood-threshold and Log-Likelihood Ratio (LLR) unknown/noise rejection.
- **Predefined Commands (15):** `start`, `pause`, `resume`, `reset`, `up`, `down`, `left`, `right`, `recharge`, `status`, `battery`, `q_learning`, `sarsa`, `expected_sarsa`, `ensemble`.
- **Two-Way Spoken Feedback (`voice/speech_feedback.py`):** Non-blocking background `pyttsx3` TTS worker announcing agent decisions, movements, position, battery, charging, obstacle/blockage/robot collisions, random events, and episode success/failure.
- **GUI Integration (`gui/voice_controls.py`):** Enable/Disable toggle, async microphone capture (`LISTEN (MIC)`), and built-in `TEST WAV` command player for microphone-free verification.
- See [docs/bonus/VOICE_SYSTEM.md](docs/bonus/VOICE_SYSTEM.md).

### Bonus 2 — Adaptive Multi-Agent RL (`agents/multi_agent/`)
- **Shared Environment (`multi_agent_env.py`):** Manages $\ge 2$ independent robots with distinct batteries, positions, and goals on the shared 12×12 warehouse (`robot_0`: `(0,0)→(11,11)`, `robot_1`: `(11,0)→(0,11)` with crossing paths).
- **Interaction & Conflict Resolution:** Simultaneous `step()` resolves same-cell conflicts and head-on swaps via `environment.transition.resolve_robot_moves()`, applying `ROBOT_COLLISION_PENALTY (-10)` on conflicts, `+50` cooperative team completion bonus, and `+2` safe-yielding bonus (competitive race mode also supported).
- **RL Algorithm (`multi_agent_controller.py`):** Independent Q-Learning (IQL) with peer-aware local state representation (nearest peer relative direction within distance 3).
- See [docs/bonus/MULTI_AGENT_RL.md](docs/bonus/MULTI_AGENT_RL.md).

### Bonus 3 — Online Reinforcement Learning (`agents/online/`)
- **Online RL Agent (`online_agent.py`):** Deep-copies a pre-trained model without mutating the source `.pkl`, performs continuous online TD updates with bounded experience replay + compact residual state abstraction (`(pos, battery_bucket, local_blocked_mask)`) + performance-triggered exploration boosts, and saves/reloads adapted models with full adaptation history.
- **Fixed Policy Baseline (`fixed_policy_agent.py`):** Frozen greedy copy of the same pre-trained policy (`0` updates) evaluated under identical post-change conditions (new corridor obstacles `(2,6), (6,9)` + elevated blockage probability `0.07`).
- See [docs/bonus/ONLINE_RL.md](docs/bonus/ONLINE_RL.md).

### Bonus 4 — Adaptive Environment (`environment/adaptive_difficulty.py`)
- Monitors rolling `window_size=20` completed episodes inside `WarehouseEnv(adaptive_difficulty=True)`.
- Automatically increases difficulty (`Easy → Medium → Hard`) when `success_rate >= 0.80` AND `average_reward >= 20.0`, decreases when `success_rate < 0.40` OR `average_reward < -100.0`, clears the window after each transition to avoid oscillation, records `transition_history`, and applies real changes (moving obstacle count `0→1→3`, blockage prob `0.02→0.05→0.10`, duration `3→5→7`, max battery `100→100→60`) between episodes on `reset()`.
- See [docs/bonus/ADAPTIVE_ENVIRONMENT.md](docs/bonus/ADAPTIVE_ENVIRONMENT.md).

### Bonus 5 — Hierarchical Reinforcement Learning (`agents/hierarchical/`)
- **Two-Level Options/Subgoal Framework:**
  - **High-Level Agent (`high_level_agent.py`):** Semi-MDP Q-Learning over abstract strategic state `(zone, battery_tier, at_charger, near_hazard)` selecting among 4 subgoals (`CHARGE_BATTERY`, `NAVIGATE_MID_AISLE`, `NAVIGATE_LOWER_GATE`, `DELIVER_TO_GOAL`) updated across multi-step option durations $\gamma^k$.
  - **Low-Level Agent (`low_level_agent.py`):** Goal-conditioned tabular Q-Learning over `(subgoal, position, local_blocked_mask, needs_charge)` executing primitive `Action(0..5)` using intrinsic subgoal rewards until achievement or timeout (`max_subgoal_steps=30`).
- See [docs/bonus/HIERARCHICAL_RL.md](docs/bonus/HIERARCHICAL_RL.md).

---

## 5. Installation & Dependencies

**Requirements:** Python 3.10+ (verified on Python 3.12.10).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies in `requirements.txt`: `numpy`, `matplotlib`, `pandas`, `PySide6`, `pyttsx3`, `sounddevice`, `pytest`.

---

## 6. Running the Project, Training, Evaluation & Tests

### Launch 2D PySide6 GUI (Core + All 5 Bonuses)
```powershell
python -m gui.main
```
Features: 2D warehouse floor plan, Manual controls (buttons + WASD/Arrows/Space), Pause/Resume, Step, Speed presets, Difficulty selector (Easy/Medium/Hard/Adaptive), Agent selector (Q-Learning, SARSA, Expected SARSA, Ensemble, Online RL, Hierarchical RL, Multi-Agent RL), live telemetry (`Last Reward`, `Total Reward`, `Steps`, `Success Rate`, `Collisions`, `Decision/Subgoal`, `Battery`), and Voice Interaction panel (Mic + sample WAV playback + TTS feedback).

### Training Commands
```powershell
python -m training.train_q_learning --episodes 5000 --difficulty medium --seed 42
python -m training.train_sarsa --episodes 5000 --difficulty medium --seed 42
python -m training.train_expected_sarsa --episodes 5000 --difficulty medium --seed 42
python -m training.train_online --base-model models/q_learning_medium.pkl --episodes 100 --seed 42 --overwrite
python -m training.train_hierarchical --episodes 1500 --difficulty medium --seed 42 --overwrite
python -m training.train_multi_agent --episodes 1500 --difficulty medium --seed 42 --overwrite
python -m voice.command_manager --generate-dataset --samples-per-command 6 --overwrite
```

### Evaluation & Plot Commands
```powershell
python -m evaluation.evaluate_ensemble --difficulty medium --episodes 50 --seed 100
python -m evaluation.evaluate_online --base-model models/q_learning_medium.pkl --pre-episodes 20 --post-episodes 150 --seed 100 --overwrite
python -m evaluation.evaluate_hierarchical --difficulty medium --episodes 50 --seed 100 --overwrite
python -m evaluation.evaluate_multi_agent --model models/multi_agent_medium.pkl --difficulty medium --episodes 50 --seed 100 --overwrite
python -m evaluation.convergence_analysis --log "Q-Learning=logs/q_learning_hard_tuned.csv" --log "SARSA=logs/sarsa_hard_tuned.csv" --log "Expected SARSA=logs/expected_sarsa_hard_tuned.csv"
```

### Run Complete Automated Test Suite
```powershell
python -m pytest -v
```
*(In headless/CI environments without a display server, prefix with `QT_QPA_PLATFORM=offscreen`.)*

---

## 7. Summary of Verified Experimental Results

### Core RL & Ensemble (50 Evaluation Episodes, Seed 100)
| Agent | Medium Avg Reward | Medium Success | Medium Steps | Hard Avg Reward | Hard Success | Hard Steps |
|---|---:|---:|---:|---:|---:|---:|
| Q-Learning | +45.94 | 88.0% | 38.10 | -162.74 | 28.0% | 60.98 |
| SARSA | -23.20 | 72.0% | 54.58 | -113.26 | 42.0% | 55.94 |
| Expected SARSA | -172.86 | 40.0% | 86.32 | -119.50 | 40.0% | 57.16 |
| **Ensemble (Q-Avg)** | **+77.34** | **94.0%** | **33.76** | **-18.16** | **68.0%** | **47.72** |

### Bonus Experiments (Verified Reproducible Runs)
| Bonus | Experiment Setup | Key Verified Result |
|---|---|---|
| **Bonus 1 (Voice MFCC + GMM-HMM)** | 15 commands, 90 WAV samples (60 train / 30 held-out test) | **30/30 (100.0%)** held-out command accuracy; silence & random noise safely rejected as `unknown` |
| **Bonus 2 (Multi-Agent RL)** | 2 cooperating IQL robots crossing paths, Medium, 50 eps, seed 100 | **100.0% team success** (R0: 100%, R1: 100%), **+343.44 team reward**, **25.48 avg steps**, **0.00 robot collisions** |
| **Bonus 3 (Online RL vs Fixed)** | Pre-trained Medium Q-Learning shifted to new obstacles `(2,6),(6,9)` + 0.07 blockage prob (20 pre / 150 post eps) | **Online RL:** 100% pre → **86.7% early / 100.0% late post-shift** (+113.17 reward, 4,938 updates) vs. **Fixed Policy:** 100% pre → **6.7% post-shift** (-561.70 reward, 0 updates) |
| **Bonus 4 (Adaptive Environment)** | 20-episode window across High / Poor / Stable policies | High: Easy→Medium→Hard (capped); Poor: Hard→Medium→Easy (floored); Stable (60% SR): stayed Medium across 60 eps |
| **Bonus 5 (Hierarchical RL)** | 2-level SMDP + goal-conditioned Q-Learning, 50 eps, seed 100 | **Medium:** **100.0% success**, **+121.00 reward**, **22.00 steps** (3.0 switches); **Hard:** **100.0% success**, **+121.00 reward**, **22.00 steps** (2.0 switches) |

---

## 8. Known Limitations & Hardware Notes
- **Microphone & Speaker Hardware:** Live microphone capture (`sounddevice`) and audible TTS (`pyttsx3` Windows SAPI5) require an active audio input/output device. When running headless or without a microphone, use the GUI's `TEST WAV` button or run `pytest` (which tests the complete MFCC + GMM-HMM + command + TTS event pipeline using real WAV files).
- **Custom Speaker Calibration:** For best live microphone accuracy with your own voice, record 5–10 WAV utterances per command into `data/voice_commands/<command>/` and re-run `python -m voice.command_manager --overwrite`.
- **Flat Tabular State Space Size:** The baseline flat agents index exact battery levels and obstacle tuples (~186k states on Hard), whereas the Hierarchical, Multi-Agent, and Online residual representations use compact local abstractions for dramatically faster convergence.
