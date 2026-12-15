
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel
)


class MetricCard(QFrame):

    def __init__(self, title, value="--"):
        super().__init__()

        self.setStyleSheet("""
            QFrame {
                background-color: #2D4032;
                border: 1px solid #4B634A;
                border-radius: 10px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(5)

        title_label = QLabel(title.upper())
        title_label.setStyleSheet("""
            color: #A2B09F;
            font-size: 10px;
            font-weight: bold;
            border: none;
            background: transparent;
        """)

        self.value_label = QLabel(str(value))
        self.value_label.setStyleSheet("""
            color: #D5E4BC;
            font-size: 21px;
            font-weight: bold;
            border: none;
            background: transparent;
        """)

        layout.addWidget(title_label)
        layout.addWidget(self.value_label)


class PerformancePanel(QFrame):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setStyleSheet("""
            QFrame {
                background-color: transparent;
                border: none;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        title = QLabel("PERFORMANCE OVERVIEW")
        title.setStyleSheet("""
            color: #B8CE9A;
            font-size: 13px;
            font-weight: bold;
            background: transparent;
        """)

        layout.addWidget(title)

        top_row = QHBoxLayout()
        bottom_row = QHBoxLayout()

        self.reward_card = MetricCard("Total Reward", "0.00")
        self.steps_card = MetricCard("Episode Steps", "0")
        self.success_card = MetricCard("Success Rate", "0%")
        self.collision_card = MetricCard("Collisions", "0")

        top_row.addWidget(self.reward_card)
        top_row.addWidget(self.steps_card)

        bottom_row.addWidget(self.success_card)
        bottom_row.addWidget(self.collision_card)

        layout.addLayout(top_row)
        layout.addLayout(bottom_row)

    def update_metrics(
        self,
        total_reward,
        episode_steps,
        success_rate,
        collisions
    ):

        self.reward_card.value_label.setText(
            f"{total_reward:.2f}"
        )

        self.steps_card.value_label.setText(
            str(episode_steps)
        )

        self.success_card.value_label.setText(
            f"{success_rate:.1f}%"
        )

        self.collision_card.value_label.setText(
            str(collisions)
        )
