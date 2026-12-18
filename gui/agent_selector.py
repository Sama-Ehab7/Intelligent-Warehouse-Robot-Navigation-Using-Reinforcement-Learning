
from pathlib import Path

from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QLabel, QComboBox
)


class AgentSelector(QFrame):

    AGENTS = {
       "Q-Learning": "models/q_learning_medium.pkl",
       "SARSA": "models/sarsa_medium.pkl",
       "Expected SARSA": "models/expected_sarsa_medium.pkl",
    }

    ENSEMBLE_MODELS = [
        "models/q_learning_medium.pkl",
        "models/sarsa_medium.pkl",
        "models/expected_sarsa_medium.pkl",
   ]

    def __init__(self, parent=None, on_change=None):
        super().__init__(parent)

        self.on_change = on_change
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
                padding: 9px;
            }

            QComboBox:hover {
                border-color: #B8CE9A;
            }

            QComboBox::drop-down {
                border: none;
                width: 25px;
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
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(9)

        title = QLabel("AGENT SELECTION")
        title.setStyleSheet("""
            color: #B8CE9A;
            font-size: 12px;
            font-weight: bold;
        """)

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

        self.selector.currentTextChanged.connect(
            self._handle_change
        )

        layout.addWidget(self.selector)

        self.description = QLabel(
            "Control the robot manually using the movement buttons."
        )

        self.description.setWordWrap(True)
        self.description.setStyleSheet("""
            color: #A2B09F;
            font-size: 11px;
        """)

        layout.addWidget(self.description)

    def _handle_change(self, selected_agent):
        descriptions = {
            "Manual Control": "Control the robot manually.",
            "Q-Learning": "Q-Learning autonomous navigation.",
            "SARSA": "SARSA autonomous navigation.",
            "Expected SARSA": "Expected SARSA autonomous navigation.",
            "Ensemble": "Combines Q-Learning, SARSA and Expected SARSA using Q-value averaging.",
        }

        self.description.setText(
            descriptions.get(selected_agent, "Selected agent.")
        )

        if self.on_change:
            self.on_change(selected_agent)

    def get_selected_agent(self):
        return self.selector.currentText()

    def get_model_path(self, agent_name):
        relative_path = self.AGENTS.get(agent_name)

        if relative_path is None:
            return None

        return self.project_root / relative_path
