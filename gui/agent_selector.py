"""PySide6 Agent and Environment Mode Selector (Core + All Bonus Modes)."""

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QVBoxLayout,
)


class AgentSelector(QFrame):

    AGENTS = {
        "Q-Learning": "models/q_learning_medium.pkl",
        "SARSA": "models/sarsa_medium.pkl",
        "Expected SARSA": "models/expected_sarsa_medium.pkl",
    }

    HARD_AGENTS = {
        "Q-Learning": "models/q_learning_hard_tuned.pkl",
        "SARSA": "models/sarsa_hard_tuned.pkl",
        "Expected SARSA": "models/expected_sarsa_hard_tuned.pkl",
    }

    BONUS_MODELS = {
        "Online RL (Adaptive)": "models/q_learning_medium.pkl",
        "Hierarchical RL (2-Level)": "models/hierarchical_medium.pkl",
        "Multi-Agent RL (2 Robots)": "models/multi_agent_medium.pkl",
    }

    ENSEMBLE_MODELS = [
        "models/q_learning_medium.pkl",
        "models/sarsa_medium.pkl",
        "models/expected_sarsa_medium.pkl",
    ]

    DIFFICULTY_MODES = [
        "Medium (Fixed)",
        "Easy (Fixed)",
        "Hard (Fixed)",
        "Adaptive Difficulty",
    ]

    def __init__(self, parent=None, on_change=None, on_difficulty_change=None):
        super().__init__(parent)

        self.on_change = on_change
        self.on_difficulty_change = on_difficulty_change
        self.project_root = Path(__file__).resolve().parents[1]

        self.setStyleSheet("""
            QFrame {
                background-color: #26382B;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
            QLabel {
                color: #E8EBDD;
                border: none;
                background: transparent;
            }
            QComboBox {
                background-color: #354A38;
                color: #F0F1E5;
                border: 1px solid #61785A;
                border-radius: 6px;
                padding: 7px;
                font-size: 11px;
            }
            QComboBox:hover {
                border-color: #B8CE9A;
            }
            QComboBox QAbstractItemView {
                background-color: #26382B;
                color: #F0F1E5;
                border: 1px solid #61785A;
                selection-background-color: #536B51;
                selection-color: white;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(7)

        title = QLabel("AGENT & ENVIRONMENT MODE")
        title.setStyleSheet("color: #B8CE9A; font-size: 11px; font-weight: bold;")
        layout.addWidget(title)

        self.selector = QComboBox()
        self.selector.addItem("Manual Control")

        for name, relative_path in self.AGENTS.items():
            model_path = self.project_root / relative_path
            if model_path.is_file() and model_path.stat().st_size > 0:
                self.selector.addItem(name)

        ensemble_available = all(
            (self.project_root / path).is_file()
            and (self.project_root / path).stat().st_size > 0
            for path in self.ENSEMBLE_MODELS
        )
        if ensemble_available:
            self.selector.addItem("Ensemble")

        for name, relative_path in self.BONUS_MODELS.items():
            model_path = self.project_root / relative_path
            if model_path.is_file() and model_path.stat().st_size > 0:
                self.selector.addItem(name)

        self.selector.currentTextChanged.connect(self._handle_change)
        layout.addWidget(self.selector)

        diff_label = QLabel("DIFFICULTY MODE")
        diff_label.setStyleSheet("color: #A2B09F; font-size: 10px; font-weight: bold;")
        layout.addWidget(diff_label)

        self.difficulty_selector = QComboBox()
        for mode in self.DIFFICULTY_MODES:
            self.difficulty_selector.addItem(mode)
        self.difficulty_selector.currentTextChanged.connect(self._handle_difficulty_change)
        layout.addWidget(self.difficulty_selector)

        self.description = QLabel(
            "Control the robot manually using the movement buttons or keyboard."
        )
        self.description.setWordWrap(True)
        self.description.setStyleSheet("color: #A2B09F; font-size: 10px;")
        layout.addWidget(self.description)

    def _handle_change(self, selected_agent):
        descriptions = {
            "Manual Control": "Control the robot manually.",
            "Q-Learning": "Trained off-policy Q-Learning autonomous policy.",
            "SARSA": "Trained on-policy SARSA autonomous policy.",
            "Expected SARSA": "Trained Expected SARSA autonomous policy.",
            "Ensemble": "Combines Q-Learning, SARSA, and Expected SARSA via Q-value averaging.",
            "Online RL (Adaptive)": "Continuously updates its Q-table online during live episodes.",
            "Hierarchical RL (2-Level)": "High-Level SMDP selects subgoals; Low-Level policy executes actions.",
            "Multi-Agent RL (2 Robots)": "Two cooperating IQL robots navigate simultaneously with collision avoidance.",
        }
        self.description.setText(descriptions.get(selected_agent, "Selected agent."))
        if self.on_change:
            self.on_change(selected_agent)

    def _handle_difficulty_change(self, selected_mode):
        if self.on_difficulty_change:
            self.on_difficulty_change(selected_mode)

    def get_selected_agent(self):
        return self.selector.currentText()

    def get_selected_difficulty_mode(self):
        return self.difficulty_selector.currentText()

    def get_model_path(self, agent_name, difficulty="medium"):
        if difficulty == "hard" and agent_name in self.HARD_AGENTS:
            candidate = self.project_root / self.HARD_AGENTS[agent_name]
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        if difficulty == "hard" and agent_name == "Hierarchical RL (2-Level)":
            candidate = self.project_root / "models/hierarchical_hard.pkl"
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate

        relative_path = self.AGENTS.get(agent_name) or self.BONUS_MODELS.get(agent_name)
        if relative_path is None:
            return None
        return self.project_root / relative_path
