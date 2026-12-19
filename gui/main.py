"""PySide6 2D Simulation Dashboard integrating Core RL + All 5 Bonus Challenges."""

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from agents.ensemble import EnsembleAgent
from agents.expected_sarsa import ExpectedSARSAAgent
from agents.hierarchical import HierarchicalAgent
from agents.multi_agent import MultiAgentController, MultiAgentWarehouseEnv
from agents.online import OnlineRLAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environment.actions import Action
from environment.config import DIFFICULTY_NAMES
from environment.warehouse_env import WarehouseEnv
from gui.agent_selector import AgentSelector
from gui.components.status_panel import StatusPanel
from gui.performance_panel import PerformancePanel
from gui.voice_controls import VoiceControls
from gui.warehouse_view import WarehouseView
from gui.welcome_dialog import WelcomeDialog
from voice.speech_feedback import SpeechFeedbackManager
from voice.voice_command_handler import VoiceCommandHandler


SPEED_PRESETS = {
    "Slow (500ms)": 500,
    "Normal (250ms)": 250,
    "Fast (100ms)": 100,
    "Turbo (40ms)": 40,
}


class WarehouseApp(QMainWindow):

    def __init__(self, show_dialogs=True, enable_audio=True):
        super().__init__()

        self.show_dialogs = bool(show_dialogs)
        self.enable_audio = bool(enable_audio)
        self.project_root = Path(__file__).resolve().parents[1]

        self.setWindowTitle("Warehouse Operations | Robot Navigation RL")
        self.setMinimumSize(1180, 800)
        self.resize(1440, 920)

        self.difficulty_mode = "Medium (Fixed)"
        self.is_multi_agent_mode = False
        self.env = WarehouseEnv(difficulty="medium")
        self.state = self.env.reset()
        self.multi_env = None
        self.multi_obs = None

        self.total_reward = 0.0
        self.last_reward = 0.0
        self.last_decision_text = "--"
        self.collisions = 0
        self.successful_episodes = 0
        self.completed_episodes = 0
        self.paused = False
        self._prev_blockages = set()

        self.active_agent_name = "Manual Control"
        self.active_agent = None

        self.agent_timer = QTimer(self)
        self.agent_timer.setInterval(250)
        self.agent_timer.timeout.connect(self.run_agent_step)

        # Voice feedback & MFCC + GMM-HMM command handler
        self.speech_feedback = SpeechFeedbackManager(
            enabled=False,
            speak_audio=self.enable_audio,
            on_message=self._on_spoken_message,
        )
        voice_model_path = self.project_root / "models" / "voice_gmm_hmm.pkl"
        self.voice_handler = VoiceCommandHandler(
            feedback=self.speech_feedback,
            model_path=voice_model_path,
        )
        self.voice_handler.register_callbacks(
            perform_action=self.perform_action,
            start_simulation=self.start_simulation,
            pause_simulation=self.pause_simulation,
            resume_simulation=self.resume_simulation,
            reset_episode=self.reset_episode,
            select_agent=self.select_agent_by_name,
            report_status=self._report_voice_status,
            report_battery=self._report_voice_battery,
        )

        self.setStyleSheet("""
            QMainWindow { background-color: #151D18; }
            QWidget { background-color: #151D18; color: #E8EBDD; font-family: "Segoe UI", "DejaVu Sans", sans-serif; }
            QLabel { color: #E8EBDD; background: transparent; }
            QFrame { border-radius: 10px; }
            QPushButton {
                background-color: #35483A;
                color: #E8EBDD;
                border: 1px solid #536B51;
                border-radius: 7px;
                padding: 8px 14px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #49634A; border-color: #B8CE9A; }
            QPushButton:pressed { background-color: #26382B; }
            QPushButton:focus { outline: none; }
            QComboBox {
                background-color: #293A2E;
                color: #E8EBDD;
                border: 1px solid #536B51;
                border-radius: 6px;
                padding: 7px;
            }
            QComboBox:hover { border-color: #B8CE9A; }
            QComboBox QAbstractItemView {
                background-color: #293A2E;
                color: #E8EBDD;
                selection-background-color: #536B51;
                selection-color: #FFFFFF;
            }
        """)

        self.build_interface()
        self.setup_keyboard_shortcuts()
        self.refresh_interface()

    # --------------------------------
    # Keyboard shortcuts
    # --------------------------------

    def setup_keyboard_shortcuts(self):
        self.shortcuts = []
        key_bindings = [
            ("Up", Action.UP),
            ("W", Action.UP),
            ("Down", Action.DOWN),
            ("S", Action.DOWN),
            ("Left", Action.LEFT),
            ("A", Action.LEFT),
            ("Right", Action.RIGHT),
            ("D", Action.RIGHT),
            ("Space", Action.WAIT),
        ]
        for key, action in key_bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(
                lambda selected_action=action: self.perform_action(selected_action)
            )
            self.shortcuts.append(shortcut)

    # --------------------------------
    # Interface
    # --------------------------------

    def build_interface(self):
        central = QWidget()
        central.setStyleSheet("background-color: #151D18;")
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # Header
        header = QHBoxLayout()
        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)

        eyebrow = QLabel("AUTONOMOUS SYSTEMS  /  OPERATIONS")
        eyebrow.setStyleSheet("color: #B8CE9A; font-size: 9px; font-weight: bold; letter-spacing: 2px;")

        title = QLabel("WAREHOUSE CONTROL")
        title.setStyleSheet("color: #F0F1E5; font-size: 24px; font-weight: 800; letter-spacing: 1px;")

        subtitle = QLabel("RL Navigation | Ensemble | Online | Adaptive | Hierarchical | Multi-Agent | Voice")
        subtitle.setStyleSheet("color: #A2B09F; font-size: 11px;")

        title_layout.addWidget(eyebrow)
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)
        header.addLayout(title_layout)
        header.addStretch()

        # Simulation transport controls: Speed, Step, Pause/Resume, Reset
        self.speed_selector = QComboBox()
        for label in SPEED_PRESETS:
            self.speed_selector.addItem(label)
        self.speed_selector.setCurrentText("Normal (250ms)")
        self.speed_selector.currentTextChanged.connect(self._handle_speed_change)
        header.addWidget(self.speed_selector)

        self.step_button = QPushButton("STEP")
        self.step_button.setMinimumHeight(38)
        self.step_button.clicked.connect(self.step_once)
        header.addWidget(self.step_button)

        self.pause_button = QPushButton("PAUSE")
        self.pause_button.setMinimumHeight(38)
        self.pause_button.clicked.connect(self.toggle_pause)
        header.addWidget(self.pause_button)

        self.reset_button = QPushButton("NEW EPISODE")
        self.reset_button.setMinimumHeight(38)
        self.reset_button.setStyleSheet("""
            QPushButton {
                background-color: #B8CE9A;
                color: #1B2A1E;
                border: none;
                border-radius: 7px;
                padding: 9px 16px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #D0E0B5; }
            QPushButton:pressed { background-color: #9DB783; }
        """)
        self.reset_button.clicked.connect(self.reset_episode)
        header.addWidget(self.reset_button)

        main_layout.addLayout(header)

        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet("background-color: #35483A; border: none;")
        main_layout.addWidget(separator)

        # Content area
        content = QHBoxLayout()
        content.setSpacing(14)

        warehouse_frame = QFrame()
        warehouse_frame.setStyleSheet("""
            QFrame {
                background-color: #202D24;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
        """)
        warehouse_layout = QVBoxLayout(warehouse_frame)
        warehouse_layout.setContentsMargins(14, 12, 14, 14)
        warehouse_layout.setSpacing(10)

        map_header = QHBoxLayout()
        map_title = QLabel("FLOOR PLAN")
        map_title.setStyleSheet("color: #E8EBDD; font-size: 13px; font-weight: bold; letter-spacing: 1px;")
        self.map_subtitle = QLabel("LIVE ENVIRONMENT")
        self.map_subtitle.setStyleSheet("color: #B8CE9A; font-size: 9px; font-weight: bold; letter-spacing: 1px;")
        map_header.addWidget(map_title)
        map_header.addStretch()
        map_header.addWidget(self.map_subtitle)
        warehouse_layout.addLayout(map_header)

        self.warehouse_view = WarehouseView()
        warehouse_layout.addWidget(self.warehouse_view, 1)
        content.addWidget(warehouse_frame, 3)

        # Scrollable right sidebar
        sidebar_container = QWidget()
        sidebar = QVBoxLayout(sidebar_container)
        sidebar.setContentsMargins(0, 0, 4, 0)
        sidebar.setSpacing(10)

        self.status_panel = StatusPanel()
        sidebar.addWidget(self.status_panel)

        self.agent_selector = AgentSelector(
            on_change=self.handle_agent_change,
            on_difficulty_change=self.handle_difficulty_change,
        )
        sidebar.addWidget(self.agent_selector)

        self.performance_panel = PerformancePanel()
        sidebar.addWidget(self.performance_panel)

        self.voice_controls = VoiceControls(
            on_toggle=self.handle_voice_toggle,
            on_listen=self.handle_voice_listen,
            on_sample_wav=self.handle_voice_sample_wav,
        )
        self.voice_controls.voice_result_received.connect(self._on_voice_result)
        self.voice_controls.voice_error_received.connect(self._on_voice_error)
        self.voice_controls.tts_message_received.connect(self._apply_spoken_message)
        sidebar.addWidget(self.voice_controls)
        sidebar.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(sidebar_container)
        content.addWidget(scroll, 1)

        main_layout.addLayout(content, 1)

        # Manual controls bar
        controls_frame = QFrame()
        controls_frame.setStyleSheet("""
            QFrame {
                background-color: #202D24;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
        """)
        controls_layout = QVBoxLayout(controls_frame)
        controls_layout.setContentsMargins(14, 10, 14, 12)
        controls_layout.setSpacing(8)

        controls_header = QHBoxLayout()
        controls_title = QLabel("MANUAL NAVIGATION")
        controls_title.setStyleSheet("color: #E8EBDD; font-size: 11px; font-weight: bold; letter-spacing: 1px;")
        controls_hint = QLabel("ARROW KEYS / WASD / VOICE COMMANDS")
        controls_hint.setStyleSheet("color: #A2B09F; font-size: 9px; font-weight: bold; letter-spacing: 1px;")
        controls_header.addWidget(controls_title)
        controls_header.addStretch()
        controls_header.addWidget(controls_hint)
        controls_layout.addLayout(controls_header)

        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(8)
        self.add_action_button(buttons_layout, "UP", Action.UP)
        self.add_action_button(buttons_layout, "DOWN", Action.DOWN)
        self.add_action_button(buttons_layout, "LEFT", Action.LEFT)
        self.add_action_button(buttons_layout, "RIGHT", Action.RIGHT)
        self.add_action_button(buttons_layout, "WAIT", Action.WAIT)

        recharge_button = QPushButton("RECHARGE")
        recharge_button.setMinimumHeight(38)
        recharge_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        recharge_button.setStyleSheet("""
            QPushButton {
                background-color: #D2B875;
                color: #263020;
                border: none;
                border-radius: 7px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #E4CD91; }
            QPushButton:pressed { background-color: #BBA15E; }
        """)
        recharge_button.clicked.connect(lambda: self.perform_action(Action.RECHARGE))
        buttons_layout.addWidget(recharge_button)
        controls_layout.addLayout(buttons_layout)
        main_layout.addWidget(controls_frame)

    def add_action_button(self, layout, text, action):
        button = QPushButton(text)
        button.setMinimumHeight(38)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(
            lambda checked=False, selected_action=action: self.perform_action(selected_action)
        )
        layout.addWidget(button)

    # --------------------------------
    # Simulation controls (Speed / Pause / Step / Difficulty)
    # --------------------------------

    def _handle_speed_change(self, label):
        interval = SPEED_PRESETS.get(label, 250)
        self.agent_timer.setInterval(interval)

    def start_simulation(self):
        self.paused = False
        self.pause_button.setText("PAUSE")
        if self.active_agent is not None:
            env = self.multi_env if self.is_multi_agent_mode else self.env
            if env is not None and not env.done:
                self.agent_timer.start()
        self.refresh_interface()

    def pause_simulation(self):
        self.paused = True
        self.agent_timer.stop()
        self.pause_button.setText("RESUME")
        self.refresh_interface()

    def resume_simulation(self):
        self.start_simulation()

    def toggle_pause(self):
        if self.paused:
            self.resume_simulation()
        else:
            self.pause_simulation()

    def step_once(self):
        """Execute a single autonomous agent step (useful when paused)."""
        if self.active_agent is not None:
            self.run_agent_step()

    def _active_difficulty_name(self):
        if self.difficulty_mode == "Easy (Fixed)":
            return "easy"
        if self.difficulty_mode == "Hard (Fixed)":
            return "hard"
        if self.difficulty_mode == "Adaptive Difficulty":
            if self.env.difficulty_controller is not None:
                return self.env.difficulty_controller.level_name
            return "easy"
        return "medium"

    def handle_difficulty_change(self, selected_mode):
        self.difficulty_mode = selected_mode
        self.agent_timer.stop()

        if selected_mode == "Easy (Fixed)":
            self.env = WarehouseEnv(difficulty="easy")
        elif selected_mode == "Hard (Fixed)":
            self.env = WarehouseEnv(difficulty="hard")
        elif selected_mode == "Adaptive Difficulty":
            self.env = WarehouseEnv(adaptive_difficulty=True)
        else:
            self.env = WarehouseEnv(difficulty="medium")

        self.state = self.env.reset()
        self._prev_blockages = set(self.state.temporary_blockages)
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.collisions = 0
        self.last_decision_text = "--"

        if self.active_agent_name != "Manual Control":
            self.handle_agent_change(self.active_agent_name)
        else:
            self.refresh_interface()

    # --------------------------------
    # Agent selection
    # --------------------------------

    def select_agent_by_name(self, name):
        idx = self.agent_selector.selector.findText(name)
        if idx >= 0:
            self.agent_selector.selector.setCurrentIndex(idx)

    def handle_agent_change(self, selected_agent):
        self.active_agent_name = selected_agent
        self.agent_timer.stop()
        self.paused = False
        self.pause_button.setText("PAUSE")

        if selected_agent == "Manual Control":
            self.is_multi_agent_mode = False
            self.multi_env = None
            self.multi_obs = None
            self.active_agent = None
            self.map_subtitle.setText("LIVE ENVIRONMENT")
            self.refresh_interface()
            return

        diff = self._active_difficulty_name()
        try:
            self.is_multi_agent_mode = False
            self.multi_env = None
            self.multi_obs = None

            if selected_agent == "Ensemble":
                q_learning = QLearningAgent.load(str(self.agent_selector.get_model_path("Q-Learning", diff)))
                sarsa = SARSAAgent.load(str(self.agent_selector.get_model_path("SARSA", diff)))
                expected_sarsa = ExpectedSARSAAgent.load(
                    str(self.agent_selector.get_model_path("Expected SARSA", diff))
                )
                self.active_agent = EnsembleAgent(q_learning, sarsa, expected_sarsa)
                self.map_subtitle.setText("ENSEMBLE (Q-VALUE AVERAGING)")

            elif selected_agent == "Online RL (Adaptive)":
                base_path = self.agent_selector.get_model_path("Online RL (Adaptive)", diff)
                self.active_agent = OnlineRLAgent.from_model_file(
                    base_path, agent_type="q_learning", online_learning_rate=0.2, online_epsilon=0.10
                )
                self.map_subtitle.setText("ONLINE RL (LIVE CONTINUOUS LEARNING)")

            elif selected_agent == "Hierarchical RL (2-Level)":
                h_path = self.agent_selector.get_model_path("Hierarchical RL (2-Level)", diff)
                self.active_agent = HierarchicalAgent.load(str(h_path))
                self.active_agent.reset_episode(max_battery=self.env.battery.max_battery)
                self.map_subtitle.setText("HIERARCHICAL RL (HIGH/LOW OPTIONS)")

            elif selected_agent == "Multi-Agent RL (2 Robots)":
                ma_path = self.agent_selector.get_model_path("Multi-Agent RL (2 Robots)", diff)
                self.active_agent = MultiAgentController.load(str(ma_path))
                self.is_multi_agent_mode = True
                self.multi_env = MultiAgentWarehouseEnv(
                    num_agents=len(self.active_agent.agent_ids),
                    mode="cooperative",
                    difficulty=diff if diff in ("easy", "medium", "hard") else "medium",
                )
                self.multi_obs = self.multi_env.reset()
                self.state = self.multi_obs["robot_0"]
                self.total_reward = 0.0
                self.last_reward = 0.0
                self.collisions = 0
                self.map_subtitle.setText("MULTI-AGENT COOPERATIVE RL (R1 & R2)")

            else:
                agent_classes = {
                    "Q-Learning": QLearningAgent,
                    "SARSA": SARSAAgent,
                    "Expected SARSA": ExpectedSARSAAgent,
                }
                agent_class = agent_classes.get(selected_agent)
                if agent_class is None:
                    return
                model_path = self.agent_selector.get_model_path(selected_agent, diff)
                self.active_agent = agent_class.load(str(model_path))
                self.map_subtitle.setText(f"AUTONOMOUS: {selected_agent.upper()}")

            self.refresh_interface()
            self.agent_timer.start()

        except Exception as error:
            self.agent_timer.stop()
            self.active_agent = None
            self.is_multi_agent_mode = False
            if self.show_dialogs:
                QMessageBox.critical(self, "Model Loading Error", f"Could not load {selected_agent}:\n{error}")
            self.agent_selector.selector.blockSignals(True)
            self.agent_selector.selector.setCurrentIndex(0)
            self.agent_selector.selector.blockSignals(False)
            self.active_agent_name = "Manual Control"
            self.refresh_interface()

    # --------------------------------
    # Autonomous execution step
    # --------------------------------

    def run_agent_step(self):
        if self.active_agent is None:
            self.agent_timer.stop()
            return

        if self.is_multi_agent_mode:
            self._run_multi_agent_step()
            return

        if self.env.done:
            self.agent_timer.stop()
            return

        try:
            prev_state = self.state
            if isinstance(self.active_agent, OnlineRLAgent):
                action = self.active_agent.choose_action(prev_state, training=True)
            elif isinstance(self.active_agent, HierarchicalAgent):
                action = self.active_agent.choose_action(prev_state, training=False)
            else:
                action = self.active_agent.choose_action(prev_state, training=False)

            self.perform_action(action, prev_state=prev_state)
        except Exception as error:
            self.agent_timer.stop()
            self.active_agent = None
            if self.show_dialogs:
                QMessageBox.critical(self, "Agent Execution Error", str(error))

    def _run_multi_agent_step(self):
        if self.multi_env is None or self.multi_env.done:
            self.agent_timer.stop()
            return

        actions = self.active_agent.choose_actions(self.multi_obs, training=False)
        self.multi_obs, rewards, agent_dones, done, info = self.multi_env.step(actions)
        self.state = self.multi_obs["robot_0"]
        self.last_reward = float(sum(rewards.values()))
        self.total_reward = float(sum(info["episode_rewards"].values()))
        self.collisions = int(info["robot_collisions_total"])
        self.last_decision_text = f"R1:{actions['robot_0'].name} | R2:{actions['robot_1'].name}"
        self.refresh_interface()

        if done:
            self.agent_timer.stop()
            self.completed_episodes += 1
            all_ok = all(info["goals_reached"].values())
            if all_ok:
                self.successful_episodes += 1
            self.refresh_interface()
            if self.speech_feedback.enabled:
                self.speech_feedback.speak(
                    f"Multi-agent episode finished: {info['termination_reason'].replace('_', ' ')}. "
                    f"Team reward {self.total_reward:.1f}."
                )
            if self.show_dialogs:
                QMessageBox.information(
                    self,
                    "Multi-Agent Episode Finished",
                    f"Outcome: {info['termination_reason']}\n"
                    f"Team Reward: {self.total_reward:.2f}\n"
                    f"Steps: {self.multi_env.step_count}\n"
                    f"Robot Collisions: {self.collisions}",
                )

    # --------------------------------
    # Single-robot step execution
    # --------------------------------

    def perform_action(self, action, prev_state=None):
        if self.is_multi_agent_mode:
            return
        if self.env.done:
            return

        prev_state = prev_state if prev_state is not None else self.state
        prev_blockages = set(self._prev_blockages)

        try:
            self.state, reward, done, info = self.env.step(action)
        except Exception as error:
            if self.show_dialogs:
                QMessageBox.critical(self, "Environment Error", str(error))
            return

        self.last_reward = float(reward)
        self.total_reward = float(self.env.episode_reward)
        self._prev_blockages = set(self.state.temporary_blockages)

        if info.get("collision") or info.get("static_collision"):
            self.collisions += 1

        # Bonus 3: Online RL updates Q-table continuously on each live transition
        if isinstance(self.active_agent, OnlineRLAgent):
            self.active_agent.update(prev_state, action, reward, next_state=self.state, done=done)
            self.last_decision_text = f"{Action(action).name} (upd:{self.active_agent.updates_applied})"
        # Bonus 5: Hierarchical RL transitions options & displays active High-Level subgoal
        elif isinstance(self.active_agent, HierarchicalAgent):
            h_res = self.active_agent.observe_transition(
                prev_state, action, reward, self.state, done, info=info, training=False
            )
            self.last_decision_text = f"{h_res['subgoal']} -> {Action(action).name}"
        # Core Ensemble: show each individual agent's suggested action + Ensemble final decision
        elif isinstance(self.active_agent, EnsembleAgent):
            ql_q = self.active_agent.agents["q_learning"].get_q_values(prev_state)
            sa_q = self.active_agent.agents["sarsa"].get_q_values(prev_state)
            es_q = self.active_agent.agents["expected_sarsa"].get_q_values(prev_state)
            ql_a = Action(int(ql_q.argmax())).name
            sa_a = Action(int(sa_q.argmax())).name
            es_a = Action(int(es_q.argmax())).name
            self.last_decision_text = f"Q:{ql_a} S:{sa_a} E:{es_a} => {Action(action).name}"
        else:
            self.last_decision_text = Action(action).name

        # Bonus 1: Event-driven spoken feedback when voice is enabled
        if self.speech_feedback.enabled:
            self.speech_feedback.announce_step_event(
                self.state,
                info,
                reward,
                done,
                agent_name=self.active_agent_name,
                prev_blockages=prev_blockages,
            )

        self.refresh_interface()

        if done:
            self.agent_timer.stop()
            self.completed_episodes += 1
            reached_goal = self.state.robot_position == self.state.goal_position
            if reached_goal:
                self.successful_episodes += 1

            if isinstance(self.active_agent, OnlineRLAgent):
                self.active_agent.end_episode(self.total_reward, reached_goal, self.env.step_count)

            self.refresh_interface()
            result = (
                "Mission completed successfully!"
                if reached_goal
                else f"Episode ended: {info.get('termination_reason')}"
            )
            if self.show_dialogs:
                QMessageBox.information(
                    self,
                    "Episode Finished",
                    f"{result}\n\n"
                    f"Reward: {self.total_reward:.2f}\n"
                    f"Steps: {self.env.step_count}\n\n"
                    "Press New Episode to try again.",
                )

    # --------------------------------
    # Voice integration handlers (Bonus 1)
    # --------------------------------

    def handle_voice_toggle(self, enabled: bool):
        self.voice_handler.set_enabled(enabled)
        if enabled:
            self.speech_feedback.speak("Voice control enabled.")

    def handle_voice_listen(self):
        started = self.voice_handler.listen_once_async(
            duration=2.2,
            on_result=lambda res: self.voice_controls.voice_result_received.emit(res),
            on_error=lambda err: self.voice_controls.voice_error_received.emit(err),
            execute_on_worker=False,
        )
        if not started:
            self.voice_controls.set_status_message("Voice: Already listening...")

    def handle_voice_sample_wav(self, wav_path: str):
        try:
            res = self.voice_handler.process_wav_file(wav_path)
            self._on_voice_result(res)
        except Exception as exc:
            self._on_voice_error(str(exc))

    def _on_voice_result(self, result: dict):
        if result.get("_pending_execution"):
            result = self.voice_handler.execute_recognized_result(result)
        cmd = result.get("command", "unknown")
        score = result.get("score")
        score_str = f"{score:.1f}" if isinstance(score, (int, float)) and score > -1e9 else "N/A"
        if cmd == "unknown" or not result.get("recognized"):
            reason = result.get("reason") or "rejected"
            best = result.get("best_candidate")
            hint = f", closest={best}" if best else ""
            self.voice_controls.set_status_message(
                f"Voice: 'unknown' ({reason}{hint}, score={score_str})"
            )
            return
        self.voice_controls.set_status_message(
            f"Voice: '{cmd}' (score={score_str}, executed={result.get('executed')})"
        )

    def _on_voice_error(self, error_text: str):
        self.voice_controls.set_status_message(f"Voice error: {error_text}")

    def _on_spoken_message(self, message: str):
        if hasattr(self, "voice_controls"):
            self.voice_controls.tts_message_received.emit(str(message))

    def _apply_spoken_message(self, message: str):
        if hasattr(self, "voice_controls"):
            self.voice_controls.set_status_message(f"TTS: {message}")

    def _report_voice_status(self):
        env = self.multi_env if self.is_multi_agent_mode else self.env
        if self.is_multi_agent_mode:
            self.speech_feedback.speak(
                f"Multi-agent mode active at step {env.step_count}. "
                f"Robot 1 at {env.positions['robot_0']}, Robot 2 at {env.positions['robot_1']}."
            )
        else:
            self.speech_feedback.announce_status(self.state, self.env, self.active_agent_name)

    def _report_voice_battery(self):
        if self.is_multi_agent_mode:
            b0 = self.multi_env.batteries["robot_0"].level
            b1 = self.multi_env.batteries["robot_1"].level
            self.speech_feedback.speak(f"Robot 1 battery {b0}, Robot 2 battery {b1}.")
        else:
            self.speech_feedback.announce_battery(self.env)

    # --------------------------------
    # Refresh dashboard & Reset
    # --------------------------------

    def refresh_interface(self):
        env = self.multi_env if self.is_multi_agent_mode else self.env
        self.warehouse_view.set_state(self.state)

        if self.is_multi_agent_mode:
            diff_text = f"Multi-Agent ({self.multi_env.difficulty.title()})"
        elif self.env.difficulty_controller is not None:
            ctrl = self.env.difficulty_controller
            lvl = self.env.current_difficulty if self.env.current_difficulty is not None else ctrl.level
            diff_text = f"Adaptive: {DIFFICULTY_NAMES[lvl].title()}"
        else:
            lvl = self.env.current_difficulty if self.env.current_difficulty is not None else 1
            diff_text = DIFFICULTY_NAMES[lvl].title()

        status_text = "Paused" if self.paused else ("Completed" if env.done else "Running")
        self.status_panel.update_status(
            self.state,
            env,
            last_reward=self.last_reward,
            decision_text=self.last_decision_text,
            difficulty_text=diff_text,
            status_text=status_text,
        )

        success_rate = (
            self.successful_episodes / self.completed_episodes * 100.0
            if self.completed_episodes > 0
            else 0.0
        )
        self.performance_panel.update_metrics(
            total_reward=self.total_reward,
            episode_steps=env.step_count,
            success_rate=success_rate,
            collisions=self.collisions,
        )

    def reset_episode(self):
        self.agent_timer.stop()
        self.paused = False
        self.pause_button.setText("PAUSE")

        if self.is_multi_agent_mode and self.multi_env is not None:
            self.multi_obs = self.multi_env.reset()
            self.state = self.multi_obs["robot_0"]
        else:
            self.state = self.env.reset()
            self._prev_blockages = set(self.state.temporary_blockages)
            if isinstance(self.active_agent, HierarchicalAgent):
                self.active_agent.reset_episode(max_battery=self.env.battery.max_battery)

        self.total_reward = 0.0
        self.last_reward = 0.0
        self.collisions = 0
        self.last_decision_text = "--"
        self.refresh_interface()

        if self.active_agent is not None:
            self.agent_timer.start()

    def closeEvent(self, event):
        self.agent_timer.stop()
        self.speech_feedback.shutdown()
        event.accept()


def main():
    app = QApplication(sys.argv)
    welcome = WelcomeDialog()
    if welcome.exec() != WelcomeDialog.DialogCode.Accepted:
        return
    window = WarehouseApp(show_dialogs=True, enable_audio=True)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
