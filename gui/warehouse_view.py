
from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont
from PySide6.QtCore import Qt, QRectF


class WarehouseView(QWidget):

    COLORS = {
        0: "#29372F",  # Open floor
        1: "#536057",  # Fixed obstacle
        2: "#789B69",  # Starting point
        3: "#C3D69B",  # Destination
        4: "#687D50",  # Shelves
        5: "#D9B96E",  # Charging station
        6: "#9C9BBA",  # Moving obstacle
        7: "#C58A68",  # Temporary blockage
    }

    TEXT_COLORS = {
        1: "#E4E9DF",
        2: "#FFFFFF",
        3: "#1B281D",
        4: "#F0F0E7",
        5: "#252719",
        6: "#FFFFFF",
        7: "#241D18",
    }

    LABELS = {
        1: "■",
        2: "S",
        3: "G",
        4: "▦",
        5: "C",
        6: "M",
        7: "X",
    }

    def __init__(self, parent=None):
        super().__init__(parent)

        self.state = None

        self.setMinimumSize(500, 500)
        self.setStyleSheet("background-color: #151A19;")

    def set_state(self, state):
        self.state = state
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), QColor("#151A19"))

        if self.state is None:
            painter.end()
            return

        grid = self.state.grid
        height, width = grid.shape

        padding = 30

        available_width = self.width() - padding * 2
        available_height = self.height() - padding * 2

        cell_size = min(
            available_width / width,
            available_height / height
        )

        grid_width = cell_size * width
        grid_height = cell_size * height

        offset_x = (self.width() - grid_width) / 2
        offset_y = (self.height() - grid_height) / 2

        # Draw subtle grid background
        background_rect = QRectF(
            offset_x - 5,
            offset_y - 5,
            grid_width + 10,
            grid_height + 10
        )

        painter.setPen(QPen(QColor("#435447"), 1))
        painter.setBrush(QBrush(QColor("#202923")))
        painter.drawRoundedRect(background_rect, 10, 10)

        # Cell font
        font = QFont("Segoe UI", max(8, int(cell_size * 0.27)))
        font.setBold(True)

        # Draw floor and obstacles
        for y in range(height):
            for x in range(width):

                cell_type = int(grid[y, x])

                rect = QRectF(
                    offset_x + x * cell_size + 2,
                    offset_y + y * cell_size + 2,
                    cell_size - 4,
                    cell_size - 4
                )

                cell_color = QColor(
                    self.COLORS.get(cell_type, "#29372F")
                )

                painter.setPen(
                    QPen(QColor("#3B4A3E"), 1)
                )

                painter.setBrush(QBrush(cell_color))

                painter.drawRoundedRect(rect, 5, 5)

                if cell_type in self.LABELS:

                    painter.setPen(
                        QColor(
                            self.TEXT_COLORS.get(
                                cell_type,
                                "#FFFFFF"
                            )
                        )
                    )

                    painter.setFont(font)

                    painter.drawText(
                        rect,
                        Qt.AlignmentFlag.AlignCenter,
                        self.LABELS[cell_type]
                    )

        # Draw other robots
        for position in getattr(self.state, "other_robots", ()):

            robot_x, robot_y = position

            self._draw_robot(
                painter,
                offset_x,
                offset_y,
                cell_size,
                robot_x,
                robot_y,
                "#D6A64F",
                "R2"
            )

        # Draw the controlled robot last
        robot_x, robot_y = self.state.robot_position

        self._draw_robot(
            painter,
            offset_x,
            offset_y,
            cell_size,
            robot_x,
            robot_y,
            "#B8D69B",
            "R1"
        )

        painter.end()

    def _draw_robot(
        self,
        painter,
        offset_x,
        offset_y,
        cell_size,
        x,
        y,
        color,
        label
    ):

        center_x = offset_x + (x + 0.5) * cell_size
        center_y = offset_y + (y + 0.5) * cell_size

        radius = cell_size * 0.34

        # Outer ring
        painter.setPen(
            QPen(QColor("#E8E9DF"), 2)
        )

        painter.setBrush(
            QBrush(QColor(color))
        )

        painter.drawEllipse(
            QRectF(
                center_x - radius,
                center_y - radius,
                radius * 2,
                radius * 2
            )
        )

        # Robot label
        painter.setPen(QColor("#172019"))

        font = QFont(
            "Segoe UI",
            max(7, int(cell_size * 0.19))
        )

        font.setBold(True)
        painter.setFont(font)

        painter.drawText(
            QRectF(
                center_x - radius,
                center_y - radius,
                radius * 2,
                radius * 2
            ),
            Qt.AlignmentFlag.AlignCenter,
            label
        )
