
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QMessageBox,
    QFrame,
)

from environment.warehouse_env import WarehouseEnv
from environment.actions import Action

from gui.welcome_dialog import WelcomeDialog
from gui.warehouse_view import WarehouseView
from gui.components.status_panel import StatusPanel
from gui.performance_panel import PerformancePanel
from gui.agent_selector import AgentSelector

from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from agents.expected_sarsa import ExpectedSARSAAgent
from agents.ensemble import EnsembleAgent


class WarehouseApp(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Warehouse Operations | Robot Navigation")
        self.setMinimumSize(1150, 780)
        self.resize(1400, 900)

        self.env = WarehouseEnv()
        self.state = self.env.reset()

        self.total_reward = 0.0
        self.collisions = 0
        self.successful_episodes = 0
        self.completed_episodes = 0

        self.active_agent = None

        self.agent_timer = QTimer(self)
        self.agent_timer.setInterval(250)
        self.agent_timer.timeout.connect(self.run_agent_step)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #151D18;
            }

            QWidget {
                background-color: #151D18;
                color: #E8EBDD;
                font-family: Segoe UI;
            }

            QLabel {
                color: #E8EBDD;
                background: transparent;
            }

            QFrame {
                border-radius: 10px;
            }

            QPushButton {
                background-color: #35483A;
                color: #E8EBDD;
                border: 1px solid #536B51;
                border-radius: 7px;
                padding: 10px 15px;
                font-size: 12px;
                font-weight: 600;
            }

            QPushButton:hover {
                background-color: #49634A;
                border-color: #B8CE9A;
            }

            QPushButton:pressed {
                background-color: #26382B;
            }

            QPushButton:focus {
                outline: none;
            }

            QComboBox {
                background-color: #293A2E;
                color: #E8EBDD;
                border: 1px solid #536B51;
                border-radius: 6px;
                padding: 8px;
            }

            QComboBox:hover {
                border-color: #B8CE9A;
            }

            QComboBox QAbstractItemView {
                background-color: #293A2E;
                color: #E8EBDD;
                selection-background-color: #536B51;
                selection-color: #FFFFFF;
            }

            QProgressBar {
                background-color: #26352A;
                border: 1px solid #465B46;
                border-radius: 5px;
                text-align: center;
                color: #E8EBDD;
            }

            QProgressBar::chunk {
                background-color: #A9C58C;
                border-radius: 4px;
            }

            QScrollBar:vertical {
                background-color: #1B2820;
                width: 9px;
                margin: 0;
            }

            QScrollBar::handle:vertical {
                background-color: #536B51;
                border-radius: 4px;
                min-height: 20px;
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

            shortcut.setContext(
                Qt.ShortcutContext.WindowShortcut
            )

            shortcut.activated.connect(
                lambda selected_action=action:
                self.perform_action(selected_action)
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
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(17)

        header = QHBoxLayout()

        title_layout = QVBoxLayout()
        title_layout.setSpacing(4)

        eyebrow = QLabel("AUTONOMOUS SYSTEMS  /  OPERATIONS")
        eyebrow.setStyleSheet("""
            color: #B8CE9A;
            font-size: 9px;
            font-weight: bold;
            letter-spacing: 2px;
        """)

        title = QLabel("WAREHOUSE CONTROL")
        title.setStyleSheet("""
            color: #F0F1E5;
            font-size: 27px;
            font-weight: 800;
            letter-spacing: 1px;
        """)

        subtitle = QLabel(
            "Robot navigation and reinforcement learning simulator"
        )
        subtitle.setStyleSheet("""
            color: #A2B09F;
            font-size: 11px;
        """)

        title_layout.addWidget(eyebrow)
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)
        header.addStretch()

        self.reset_button = QPushButton("NEW EPISODE")
        self.reset_button.setMinimumHeight(42)
        self.reset_button.setStyleSheet("""
            QPushButton {
                background-color: #B8CE9A;
                color: #1B2A1E;
                border: none;
                border-radius: 7px;
                padding: 11px 19px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #D0E0B5;
            }

            QPushButton:pressed {
                background-color: #9DB783;
            }
        """)

        self.reset_button.clicked.connect(self.reset_episode)
        header.addWidget(self.reset_button)

        main_layout.addLayout(header)

        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet(
            "background-color: #35483A; border: none;"
        )

        main_layout.addWidget(separator)

        content = QHBoxLayout()
        content.setSpacing(17)

        warehouse_frame = QFrame()
        warehouse_frame.setStyleSheet("""
            QFrame {
                background-color: #202D24;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
        """)

        warehouse_layout = QVBoxLayout(warehouse_frame)
        warehouse_layout.setContentsMargins(17, 15, 17, 17)
        warehouse_layout.setSpacing(12)

        map_header = QHBoxLayout()

        map_title = QLabel("FLOOR PLAN")
        map_title.setStyleSheet("""
            color: #E8EBDD;
            font-size: 14px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        map_subtitle = QLabel("LIVE ENVIRONMENT")
        map_subtitle.setStyleSheet("""
            color: #B8CE9A;
            font-size: 9px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        map_header.addWidget(map_title)
        map_header.addStretch()
        map_header.addWidget(map_subtitle)

        warehouse_layout.addLayout(map_header)

        self.warehouse_view = WarehouseView()
        warehouse_layout.addWidget(self.warehouse_view, 1)

        content.addWidget(warehouse_frame, 3)

        sidebar = QVBoxLayout()
        sidebar.setSpacing(13)

        self.status_panel = StatusPanel()
        sidebar.addWidget(self.status_panel)

        self.agent_selector = AgentSelector(
            on_change=self.handle_agent_change
        )
        sidebar.addWidget(self.agent_selector)

        self.performance_panel = PerformancePanel()
        sidebar.addWidget(self.performance_panel)

        sidebar.addStretch()

        content.addLayout(sidebar, 1)

        main_layout.addLayout(content, 1)

        controls_frame = QFrame()
        controls_frame.setStyleSheet("""
            QFrame {
                background-color: #202D24;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
        """)

        controls_layout = QVBoxLayout(controls_frame)
        controls_layout.setContentsMargins(17, 14, 17, 15)
        controls_layout.setSpacing(12)

        controls_header = QHBoxLayout()

        controls_title = QLabel("MANUAL NAVIGATION")
        controls_title.setStyleSheet("""
            color: #E8EBDD;
            font-size: 12px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        controls_hint = QLabel("ARROW KEYS / WASD")
        controls_hint.setStyleSheet("""
            color: #A2B09F;
            font-size: 9px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        controls_header.addWidget(controls_title)
        controls_header.addStretch()
        controls_header.addWidget(controls_hint)

        controls_layout.addLayout(controls_header)

        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(9)

        self.add_action_button(buttons_layout, "UP", Action.UP)
        self.add_action_button(buttons_layout, "DOWN", Action.DOWN)
        self.add_action_button(buttons_layout, "LEFT", Action.LEFT)
        self.add_action_button(buttons_layout, "RIGHT", Action.RIGHT)
        self.add_action_button(buttons_layout, "WAIT", Action.WAIT)

        recharge_button = QPushButton("RECHARGE")
        recharge_button.setMinimumHeight(42)
        recharge_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        recharge_button.setStyleSheet("""
            QPushButton {
                background-color: #D2B875;
                color: #263020;
                border: none;
                border-radius: 7px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #E4CD91;
            }

            QPushButton:pressed {
                background-color: #BBA15E;
            }
        """)

        recharge_button.clicked.connect(
            lambda: self.perform_action(Action.RECHARGE)
        )

        buttons_layout.addWidget(recharge_button)
        controls_layout.addLayout(buttons_layout)

        main_layout.addWidget(controls_frame)

        footer = QHBoxLayout()

        footer_left = QLabel(
            "INTELLIGENT WAREHOUSE ROBOT NAVIGATION"
        )

        footer_left.setStyleSheet("""
            color: #82917F;
            font-size: 9px;
            letter-spacing: 1px;
        """)

        footer_right = QLabel(
            "OBJECTIVE: REACH THE DESTINATION"
        )

        footer_right.setStyleSheet("""
            color: #B8CE9A;
            font-size: 9px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        footer.addWidget(footer_left)
        footer.addStretch()
        footer.addWidget(footer_right)

        main_layout.addLayout(footer)

    # --------------------------------
    # Action buttons
    # --------------------------------

    def add_action_button(self, layout, text, action):

        button = QPushButton(text)
        button.setMinimumHeight(42)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        button.clicked.connect(
            lambda checked=False, selected_action=action:
            self.perform_action(selected_action)
        )

        layout.addWidget(button)

    # --------------------------------
    # Agent selection
    # --------------------------------

    def handle_agent_change(self, selected_agent):

        if selected_agent == "Manual Control":
            self.agent_timer.stop()
            self.active_agent = None
            return

        try:
            self.agent_timer.stop()

            if selected_agent == "Ensemble":

                q_learning = QLearningAgent.load(
                    str(
                        self.agent_selector.get_model_path(
                            "Q-Learning"
                        )
                    )
                )

                sarsa = SARSAAgent.load(
                    str(
                        self.agent_selector.get_model_path(
                            "SARSA"
                        )
                    )
                )

                expected_sarsa = ExpectedSARSAAgent.load(
                    str(
                        self.agent_selector.get_model_path(
                            "Expected SARSA"
                        )
                    )
                )

                self.active_agent = EnsembleAgent(
                    q_learning,
                    sarsa,
                    expected_sarsa,
                )

            else:

                agent_classes = {
                    "Q-Learning": QLearningAgent,
                    "SARSA": SARSAAgent,
                    "Expected SARSA": ExpectedSARSAAgent,
                }

                agent_class = agent_classes.get(selected_agent)

                if agent_class is None:
                    return

                model_path = self.agent_selector.get_model_path(
                    selected_agent
                )

                self.active_agent = agent_class.load(
                    str(model_path)
                )

            self.agent_timer.start()

        except Exception as error:

            self.agent_timer.stop()
            self.active_agent = None

            QMessageBox.critical(
                self,
                "Model Loading Error",
                f"Could not load {selected_agent}:\n{error}"
            )

            self.agent_selector.selector.blockSignals(True)
            self.agent_selector.selector.setCurrentIndex(0)
            self.agent_selector.selector.blockSignals(False)

    # --------------------------------
    # Autonomous agent execution
    # --------------------------------

    def run_agent_step(self):

        if self.active_agent is None:
            self.agent_timer.stop()
            return

        if self.env.done:
            self.agent_timer.stop()
            return

        try:
            action = self.active_agent.choose_action(
                self.state,
                training=False
            )

            self.perform_action(action)

        except Exception as error:

            self.agent_timer.stop()
            self.active_agent = None

            QMessageBox.critical(
                self,
                "Agent Execution Error",
                str(error)
            )

    # --------------------------------
    # Robot actions
    # --------------------------------

    def perform_action(self, action):

        if self.env.done:
            return

        try:
            self.state, reward, done, info = self.env.step(action)

        except Exception as error:
            QMessageBox.critical(
                self,
                "Environment Error",
                str(error)
            )
            return

        self.total_reward = self.env.episode_reward

        if info.get("collision"):
            self.collisions += 1

        self.refresh_interface()

        if done:

            self.agent_timer.stop()
            self.completed_episodes += 1

            reached_goal = (
                self.state.robot_position == self.state.goal_position
            )

            if reached_goal:
                self.successful_episodes += 1

            self.refresh_interface()

            result = (
                "Mission completed successfully!"
                if reached_goal
                else f"Episode ended: {info.get('termination_reason')}"
            )

            QMessageBox.information(
                self,
                "Episode Finished",
                f"{result}\n\n"
                f"Reward: {self.total_reward:.2f}\n"
                f"Steps: {self.env.step_count}\n\n"
                "Press New Episode to try again."
            )

    # --------------------------------
    # Refresh dashboard
    # --------------------------------

    def refresh_interface(self):

        self.warehouse_view.set_state(self.state)

        self.status_panel.update_status(
            self.state,
            self.env,
            reward=self.total_reward
        )

        success_rate = (
            self.successful_episodes / self.completed_episodes * 100
            if self.completed_episodes > 0
            else 0
        )

        self.performance_panel.update_metrics(
            total_reward=self.total_reward,
            episode_steps=self.env.step_count,
            success_rate=success_rate,
            collisions=self.collisions
        )

    # --------------------------------
    # Reset
    # --------------------------------

    def reset_episode(self):

        self.agent_timer.stop()

        self.state = self.env.reset()

        self.total_reward = 0.0
        self.collisions = 0

        self.refresh_interface()

        if self.active_agent is not None:
            self.agent_timer.start()

    # --------------------------------
    # Close application
    # --------------------------------

    def closeEvent(self, event):

        self.agent_timer.stop()
        event.accept()


def main():

    app = QApplication(sys.argv)

    welcome = WelcomeDialog()

    if welcome.exec() != WelcomeDialog.DialogCode.Accepted:
        return

    window = WarehouseApp()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
