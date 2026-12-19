
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QRadialGradient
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

from gui.theme import GLASS_BUTTON_QSS, GLASS_CARD_QSS, PRIMARY_GLOW_BUTTON_QSS, apply_neon_glow


class WelcomeDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Warehouse Navigation")
        self.setFixedSize(760, 620)

        self.setStyleSheet(GLASS_BUTTON_QSS + """
            QDialog {
                background-color: #090616;
                color: #F3F0FF;
                font-family: "Segoe UI", "DejaVu Sans", sans-serif;
            }

            QWidget {
                background: transparent;
            }

            QLabel {
                background: transparent;
                border: none;
            }

            QFrame#section {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(52, 38, 96, 170),
                    stop:0.55 rgba(24, 18, 46, 185),
                    stop:1 rgba(15, 11, 30, 205)
                );
                border: 1px solid rgba(167, 139, 250, 78);
                border-top: 1px solid rgba(221, 214, 254, 130);
                border-radius: 14px;
            }

            QLabel#eyebrow {
                color: #C4B5FD;
                font-size: 10px;
                font-weight: bold;
                letter-spacing: 2px;
            }

            QLabel#heading {
                color: #FFFFFF;
                font-size: 25px;
                font-weight: bold;
            }

            QLabel#subtitle {
                color: #A59AC8;
                font-size: 11px;
            }

            QLabel#section_title {
                color: #C4B5FD;
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 1.2px;
            }

            QLabel#symbol {
                color: #DDD6FE;
                font-size: 17px;
                font-weight: bold;
                min-width: 28px;
            }

            QLabel#description {
                color: #CBC4E3;
                font-size: 12px;
            }

            QPushButton#start {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #A855F7,
                    stop:0.55 #7C3AED,
                    stop:1 #5B21B6
                );
                color: #FFFFFF;
                border: 1px solid #DDD6FE;
                border-radius: 11px;
                padding: 11px 22px;
                font-size: 12px;
                font-weight: bold;
            }

            QPushButton#start:hover {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #C084FC,
                    stop:0.55 #8B5CF6,
                    stop:1 #6D28D9
                );
                border: 1px solid #F5F3FF;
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
            "color: #A59AC8; font-size: 10px; font-weight: bold;"
        )
        navigation.addWidget(self.page_indicator, 1)

        self.next_button = QPushButton("NEXT →")
        self.next_button.clicked.connect(self.go_next)
        navigation.addWidget(self.next_button)

        root.addLayout(navigation)

        self.update_navigation()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, QColor("#090616"))
        base.setColorAt(1.0, QColor("#110B26"))
        painter.fillRect(self.rect(), base)

        orb = QRadialGradient(QPointF(w * 0.2, h * 0.15), max(w, h) * 0.55)
        orb.setColorAt(0.0, QColor(139, 92, 246, 90))
        orb.setColorAt(1.0, QColor(139, 92, 246, 0))
        painter.fillRect(self.rect(), orb)

        orb2 = QRadialGradient(QPointF(w * 0.85, h * 0.85), max(w, h) * 0.45)
        orb2.setColorAt(0.0, QColor(168, 85, 247, 72))
        orb2.setColorAt(1.0, QColor(168, 85, 247, 0))
        painter.fillRect(self.rect(), orb2)
        painter.end()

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
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #A855F7, stop:0.6 #6366F1, stop:1 rgba(99,102,241,0)); border: none;"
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
            "color: #EDE9FE; font-size: 15px;"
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
                "color: #DDD6FE; font-size: 10px; font-weight: bold;"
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
                "color: #C4B5FD; font-size: 13px; font-weight: bold;"
            )

            text_layout = QVBoxLayout()

            heading = QLabel(heading_text)
            heading.setStyleSheet(
                "color: #F5F3FF; font-size: 12px; font-weight: bold;"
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
                "color: #A855F7; font-size: 19px; font-weight: bold;"
            )
            number_label.setFixedWidth(35)

            text_layout = QVBoxLayout()

            heading = QLabel(heading_text)
            heading.setStyleSheet(
                "color: #F5F3FF; font-size: 11px; font-weight: bold;"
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
            "color: #C4B5FD; font-size: 11px; font-weight: bold; letter-spacing: 1px;"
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
