"""PySide6 live status panel showing position, goal, step reward, decision/subgoal, difficulty, and battery."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
)


from gui.theme import GLASS_CARD_QSS


class StatusPanel(QFrame):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setStyleSheet(GLASS_CARD_QSS + """
            QLabel {
                color: #EDE9FE;
                border: none;
                background: transparent;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 10, 15, 10)
        layout.setSpacing(5)

        title = QLabel("ROBOT STATUS")
        title.setStyleSheet("""
            color: #C4B5FD;
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 1.4px;
        """)
        layout.addWidget(title)

        self.position = self._add_row(layout, "Position", "--")
        self.goal = self._add_row(layout, "Destination", "--")
        self.steps = self._add_row(layout, "Steps", "--")
        self.reward = self._add_row(layout, "Last Reward", "0.00")
        self.decision = self._add_row(layout, "Decision", "--")
        self.decision.setWordWrap(True)
        self.difficulty = self._add_row(layout, "Difficulty", "Medium")
        self.status = self._add_row(layout, "Status", "Ready")

        battery_header = QHBoxLayout()

        battery_label = QLabel("BATTERY")
        battery_label.setStyleSheet("""
            color: #A59AC8;
            font-size: 10px;
            font-weight: bold;
            letter-spacing: 1px;
        """)

        self.battery_text = QLabel("--")
        self.battery_text.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.battery_text.setStyleSheet("""
            color: #F5F3FF;
            font-size: 11px;
            font-weight: bold;
        """)

        battery_header.addWidget(battery_label)
        battery_header.addWidget(self.battery_text)

        layout.addLayout(battery_header)

        self.battery_bar = QProgressBar()
        self.battery_bar.setRange(0, 100)
        self.battery_bar.setTextVisible(False)
        self.battery_bar.setFixedHeight(10)
        layout.addWidget(self.battery_bar)

    def _add_row(self, layout, label, initial):
        row = QHBoxLayout()

        name = QLabel(label)
        name.setStyleSheet("color: #A59AC8; font-size: 11px;")

        value = QLabel(initial)
        value.setStyleSheet("color: #F5F3FF; font-size: 11px; font-weight: bold;")
        value.setAlignment(Qt.AlignmentFlag.AlignRight)

        row.addWidget(name)
        row.addWidget(value)
        layout.addLayout(row)
        return value

    def update_status(
        self,
        state,
        env,
        last_reward=0.0,
        decision_text="--",
        difficulty_text="Medium",
        status_text=None,
    ):
        self.position.setText(str(state.robot_position))
        self.goal.setText(str(state.goal_position))
        self.steps.setText(str(env.step_count))
        self.reward.setText(f"{float(last_reward):.2f}")
        self.decision.setText(str(decision_text))
        self.difficulty.setText(str(difficulty_text))

        if hasattr(env, "battery"):
            battery = env.battery.level
            maximum = env.battery.max_battery
        else:
            battery = state.battery_level
            maximum = getattr(env, "max_battery", 100)

        percentage = int((battery / maximum) * 100) if maximum else 0
        self.battery_text.setText(f"{battery}/{maximum}")
        self.battery_bar.setValue(max(0, min(100, percentage)))

        if percentage <= 20:
            chunk_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #FB7185)"
        elif percentage <= 50:
            chunk_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #D97706, stop:1 #FBBF24)"
        else:
            chunk_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:0.6 #A855F7, stop:1 #E879F9)"

        self.battery_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: rgba(12, 9, 26, 215);
                border: 1px solid rgba(167, 139, 250, 72);
                border-radius: 5px;
            }}
            QProgressBar::chunk {{
                background: {chunk_grad};
                border-radius: 4px;
            }}
        """)

        if status_text is not None:
            self.status.setText(str(status_text))
        else:
            self.status.setText("Completed" if env.done else "Running")
        self.status.setStyleSheet("color: #C4B5FD; font-size: 11px; font-weight: bold;")
