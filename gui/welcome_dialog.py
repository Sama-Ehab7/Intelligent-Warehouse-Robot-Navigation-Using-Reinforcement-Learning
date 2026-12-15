
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QFrame,
    QStackedWidget,
)


class WelcomeDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Warehouse Navigation")
        self.setFixedSize(760, 620)

        self.setStyleSheet("""
            QDialog {
                background-color: #151A19;
                color: #E8E9DF;
                font-family: Segoe UI;
            }

            QLabel {
                background: transparent;
                border: none;
            }

            QFrame#section {
                background-color: #202725;
                border: 1px solid #34403A;
                border-radius: 9px;
            }

            QLabel#eyebrow {
                color: #A0AD91;
                font-size: 10px;
                font-weight: bold;
            }

            QLabel#heading {
                color: #F0F0E7;
                font-size: 25px;
                font-weight: bold;
            }

            QLabel#subtitle {
                color: #89958A;
                font-size: 11px;
            }

            QLabel#section_title {
                color: #B7C8A5;
                font-size: 11px;
                font-weight: bold;
            }

            QLabel#symbol {
                color: #D6E6B5;
                font-size: 17px;
                font-weight: bold;
                min-width: 28px;
            }

            QLabel#description {
                color: #C3CAC1;
                font-size: 12px;
            }

            QPushButton {
                background-color: #34403A;
                color: #E8E9DF;
                border: 1px solid #4A574D;
                border-radius: 6px;
                padding: 11px 22px;
                font-size: 12px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #46564A;
            }

            QPushButton#start {
                background-color: #C3D69B;
                color: #172019;
                border: none;
            }

            QPushButton#start:hover {
                background-color: #D5E6B1;
            }
        """)

        self.current_page = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(30, 25, 30, 25)
        root.setSpacing(17)

        eyebrow = QLabel("INTELLIGENT WAREHOUSE SYSTEM")
        eyebrow.setObjectName("eyebrow")
        root.addWidget(eyebrow)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        self.stack.addWidget(self.create_welcome_page())
        self.stack.addWidget(self.create_map_page())
        self.stack.addWidget(self.create_controls_page())
        self.stack.addWidget(self.create_rules_page())

        navigation = QHBoxLayout()

        self.back_button = QPushButton("← BACK")
        self.back_button.clicked.connect(self.go_back)
        navigation.addWidget(self.back_button)

        self.page_indicator = QLabel("01 / 04")
        self.page_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_indicator.setStyleSheet(
            "color: #89958A; font-size: 10px; font-weight: bold;"
        )
        navigation.addWidget(self.page_indicator, 1)

        self.next_button = QPushButton("NEXT →")
        self.next_button.clicked.connect(self.go_next)
        navigation.addWidget(self.next_button)

        root.addLayout(navigation)

        self.update_navigation()

    # --------------------------------
    # PAGE 1: WELCOME
    # --------------------------------

    def create_welcome_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 35, 0, 20)
        layout.setSpacing(18)

        title = QLabel("WAREHOUSE\nNAVIGATION")
        title.setObjectName("heading")
        title.setStyleSheet("font-size: 37px;")
        layout.addWidget(title)

        subtitle = QLabel("MISSION BRIEFING  /  01")
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)

        line = QFrame()
        line.setFixedHeight(2)
        line.setStyleSheet(
            "background-color: #C3D69B; border: none;"
        )
        layout.addWidget(line)

        mission = self.section()
        mission_layout = QVBoxLayout(mission)
        mission_layout.setContentsMargins(20, 20, 20, 20)
        mission_layout.setSpacing(12)

        heading = QLabel("YOUR ASSIGNMENT")
        heading.setObjectName("section_title")

        description = QLabel(
            "You are in control of an autonomous warehouse robot.\n\n"
            "Navigate through the warehouse, avoid obstacles, "
            "manage your battery, and reach your destination."
        )
        description.setWordWrap(True)
        description.setStyleSheet(
            "color: #E1E5DA; font-size: 15px;"
        )

        mission_layout.addWidget(heading)
        mission_layout.addWidget(description)

        layout.addWidget(mission)

        note = QLabel(
            "Before deployment, review the map, controls, and mission rules."
        )
        note.setObjectName("subtitle")
        note.setWordWrap(True)
        layout.addWidget(note)

        layout.addStretch()

        return page

    # --------------------------------
    # PAGE 2: MAP LEGEND
    # --------------------------------

    def create_map_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 10)
        layout.setSpacing(15)

        title = QLabel("KNOW YOUR WAREHOUSE")
        title.setObjectName("heading")

        subtitle = QLabel(
            "02  /  MAP LEGEND — IDENTIFY EVERY CELL"
        )
        subtitle.setObjectName("subtitle")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        section = self.section()

        grid_layout = QGridLayout(section)
        grid_layout.setContentsMargins(20, 20, 20, 20)
        grid_layout.setHorizontalSpacing(25)
        grid_layout.setVerticalSpacing(19)

        symbols = [
            ("R", "YOUR ROBOT", "The robot you control."),
            ("G", "DESTINATION", "Reach this tile to complete the mission."),
            ("M", "MOVING OBSTACLE", "Moves around the warehouse over time."),
            ("X", "TEMPORARY BLOCKAGE", "A cell blocked for a limited time."),
            ("#", "FIXED OBSTACLE", "A permanent wall. Cannot be crossed."),
            ("S", "SHELF", "Warehouse storage that blocks movement."),
            ("C", "CHARGING STATION", "The location where you recharge."),
            ("r", "OTHER ROBOT", "Another robot in multi-agent mode."),
        ]

        for index, (symbol, name, description) in enumerate(symbols):

            row = index // 2
            col = (index % 2) * 2

            symbol_label = QLabel(symbol)
            symbol_label.setObjectName("symbol")

            text_layout = QVBoxLayout()

            name_label = QLabel(name)
            name_label.setStyleSheet(
                "color: #D2DDBE; font-size: 10px; font-weight: bold;"
            )

            desc_label = QLabel(description)
            desc_label.setObjectName("description")
            desc_label.setWordWrap(True)

            text_layout.addWidget(name_label)
            text_layout.addWidget(desc_label)

            grid_layout.addWidget(symbol_label, row, col)
            grid_layout.addLayout(text_layout, row, col + 1)

        layout.addWidget(section)
        layout.addStretch()

        return page

    # --------------------------------
    # PAGE 3: CONTROLS
    # --------------------------------

    def create_controls_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 10)
        layout.setSpacing(15)

        title = QLabel("TAKE CONTROL")
        title.setObjectName("heading")

        subtitle = QLabel("03  /  MOVEMENT & ROBOT ACTIONS")
        subtitle.setObjectName("subtitle")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        controls = [
            (
                "↑  ↓  ←  →",
                "MOVEMENT",
                "Move the robot one cell in the selected direction. "
                "WASD keys work too."
            ),
            (
                "SPACE",
                "WAIT",
                "Stay in the same cell for one turn. The environment "
                "continues evolving, so moving obstacles may move."
            ),
            (
                "RECHARGE",
                "BATTERY RECOVERY",
                "Recharge while standing on the C charging station. "
                "Using this action elsewhere will not restore battery."
            ),
        ]

        for key, heading_text, description in controls:

            section = self.section()

            row = QHBoxLayout(section)
            row.setContentsMargins(18, 17, 18, 17)
            row.setSpacing(18)

            key_label = QLabel(key)
            key_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            key_label.setMinimumWidth(115)
            key_label.setStyleSheet(
                "color: #D2DDBE; font-size: 13px; font-weight: bold;"
            )

            text_layout = QVBoxLayout()

            heading = QLabel(heading_text)
            heading.setStyleSheet(
                "color: #E8E9DF; font-size: 12px; font-weight: bold;"
            )

            detail = QLabel(description)
            detail.setObjectName("description")
            detail.setWordWrap(True)

            text_layout.addWidget(heading)
            text_layout.addWidget(detail)

            row.addWidget(key_label)
            row.addLayout(text_layout, 1)

            layout.addWidget(section)

        layout.addStretch()

        return page

    # --------------------------------
    # PAGE 4: MISSION RULES
    # --------------------------------

    def create_rules_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 10)
        layout.setSpacing(15)

        title = QLabel("MISSION RULES")
        title.setObjectName("heading")

        subtitle = QLabel("04  /  HOW TO COMPLETE THE MISSION")
        subtitle.setObjectName("subtitle")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        rules = [
            (
                "01",
                "REACH THE GOAL",
                "Move your robot to the G tile to finish successfully."
            ),
            (
                "02",
                "WATCH YOUR BATTERY",
                "Movement and waiting consume battery. Use the charging "
                "station before your battery runs out."
            ),
            (
                "03",
                "AVOID COLLISIONS",
                "Walls, shelves, moving obstacles and temporary blockages "
                "prevent movement. Collisions can reduce your reward."
            ),
            (
                "04",
                "WATCH THE STEP LIMIT",
                "You must reach the destination before the maximum "
                "number of steps is reached."
            ),
        ]

        for number, heading_text, description in rules:

            section = self.section()

            row = QHBoxLayout(section)
            row.setContentsMargins(18, 14, 18, 14)
            row.setSpacing(18)

            number_label = QLabel(number)
            number_label.setStyleSheet(
                "color: #A6BB85; font-size: 19px; font-weight: bold;"
            )
            number_label.setFixedWidth(35)

            text_layout = QVBoxLayout()

            heading = QLabel(heading_text)
            heading.setStyleSheet(
                "color: #E8E9DF; font-size: 11px; font-weight: bold;"
            )

            detail = QLabel(description)
            detail.setObjectName("description")
            detail.setWordWrap(True)

            text_layout.addWidget(heading)
            text_layout.addWidget(detail)

            row.addWidget(number_label)
            row.addLayout(text_layout, 1)

            layout.addWidget(section)

        layout.addStretch()

        final_note = QLabel(
            "YOUR MISSION: REACH G. KEEP YOUR ROBOT OPERATIONAL."
        )
        final_note.setStyleSheet(
            "color: #C3D69B; font-size: 11px; font-weight: bold;"
        )
        final_note.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(final_note)

        return page

    # --------------------------------
    # SHARED SECTION
    # --------------------------------

    @staticmethod
    def section():

        frame = QFrame()
        frame.setObjectName("section")

        return frame

    # --------------------------------
    # PAGE NAVIGATION
    # --------------------------------

    def go_next(self):

        if self.current_page < 3:

            self.current_page += 1
            self.stack.setCurrentIndex(self.current_page)
            self.update_navigation()

        else:

            self.accept()

    def go_back(self):

        if self.current_page > 0:

            self.current_page -= 1
            self.stack.setCurrentIndex(self.current_page)
            self.update_navigation()

    def update_navigation(self):

        self.back_button.setVisible(self.current_page > 0)

        self.page_indicator.setText(
            f"{self.current_page + 1:02d}  /  04"
        )

        if self.current_page == 3:

            self.next_button.setText("START SIMULATION  →")
            self.next_button.setObjectName("start")

        else:

            self.next_button.setText("NEXT  →")
            self.next_button.setObjectName("")

        self.next_button.style().unpolish(self.next_button)
        self.next_button.style().polish(self.next_button)
        self.next_button.update()
