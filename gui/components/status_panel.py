
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar
)
from PySide6.QtCore import Qt


class StatusPanel(QFrame):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setStyleSheet("""
            QFrame {
                background-color: #26382B;
                border: 1px solid #455B45;
                border-radius: 12px;
            }

            QLabel {
                color: #E8EBDD;
                border: none;
                background: transparent;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("ROBOT STATUS")
        title.setStyleSheet("""
            color: #B8CE9A;
            font-size: 13px;
            font-weight: bold;
        """)
        layout.addWidget(title)

        self.position = self._add_row(layout, "Position", "--")
        self.goal = self._add_row(layout, "Destination", "--")
        self.steps = self._add_row(layout, "Steps", "--")
        self.reward = self._add_row(layout, "Last Reward", "--")
        self.status = self._add_row(layout, "Status", "Ready")

        battery_header = QHBoxLayout()

        battery_label = QLabel("BATTERY")
        battery_label.setStyleSheet("""
            color: #A2B09F;
            font-size: 11px;
            font-weight: bold;
        """)

        self.battery_text = QLabel("--")
        self.battery_text.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.battery_text.setStyleSheet("""
            color: #E8EBDD;
            font-size: 11px;
            font-weight: bold;
        """)

        battery_header.addWidget(battery_label)
        battery_header.addWidget(self.battery_text)

        layout.addLayout(battery_header)

        self.battery_bar = QProgressBar()
        self.battery_bar.setRange(0, 100)
        self.battery_bar.setTextVisible(False)
        self.battery_bar.setFixedHeight(9)

        self.battery_bar.setStyleSheet("""
            QProgressBar {
                background-color: #1B2920;
                border: none;
                border-radius: 4px;
            }

            QProgressBar::chunk {
                background-color: #A9C58C;
                border-radius: 4px;
            }
        """)

        layout.addWidget(self.battery_bar)

    def _add_row(self, layout, label, initial):

        row = QHBoxLayout()

        name = QLabel(label)
        name.setStyleSheet("""
            color: #A2B09F;
            font-size: 12px;
        """)

        value = QLabel(initial)
        value.setStyleSheet("""
            color: #F0F1E5;
            font-size: 12px;
            font-weight: bold;
        """)

        value.setAlignment(Qt.AlignmentFlag.AlignRight)

        row.addWidget(name)
        row.addWidget(value)

        layout.addLayout(row)

        return value

    def update_status(self, state, env, reward=0):

        self.position.setText(str(state.robot_position))
        self.goal.setText(str(state.goal_position))
        self.steps.setText(str(env.step_count))
        self.reward.setText(f"{reward:.2f}")

        battery = env.battery.level
        maximum = env.battery.max_battery

        percentage = (
            int((battery / maximum) * 100)
            if maximum else 0
        )

        self.battery_text.setText(f"{battery}/{maximum}")
        self.battery_bar.setValue(percentage)

        if percentage <= 20:
            color = "#C77B70"
        elif percentage <= 50:
            color = "#D2B875"
        else:
            color = "#A9C58C"

        self.battery_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: #1B2920;
                border: none;
                border-radius: 4px;
            }}

            QProgressBar::chunk {{
                background-color: {color};
                border-radius: 4px;
            }}
        """)

        self.status.setText(
            "Completed" if env.done else "Running"
        )

        self.status.setStyleSheet("""
            color: #B8CE9A;
            font-size: 12px;
            font-weight: bold;
        """)
