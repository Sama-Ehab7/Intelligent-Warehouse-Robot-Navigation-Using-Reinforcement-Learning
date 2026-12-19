"""PySide6 Midnight Violet Glassmorphism 2D warehouse floor plan renderer."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from gui.components.robot_visual import draw_robot


class WarehouseView(QWidget):

    COLORS = {
        0: "#17122D",  # Open floor (frosted midnight indigo)
        1: "#2A2247",  # Fixed obstacle (elevated dark slate glass)
        2: "#2563EB",  # Starting point (luminous cobalt)
        3: "#10B981",  # Destination (neon emerald)
        4: "#3B2868",  # Shelves (deep royal violet glass)
        5: "#D97706",  # Charging station (warm glowing amber)
        6: "#C026D3",  # Moving obstacle (electric magenta)
        7: "#E11D48",  # Temporary blockage (neon rose-crimson)
    }

    BORDER_COLORS = {
        0: QColor(139, 92, 246, 36),
        1: QColor(167, 139, 250, 90),
        2: QColor(147, 197, 253, 185),
        3: QColor(110, 231, 183, 215),
        4: QColor(196, 181, 253, 115),
        5: QColor(253, 224, 71, 210),
        6: QColor(240, 171, 252, 215),
        7: QColor(253, 164, 175, 215),
    }

    GLOW_CELLS = {
        3: QColor(16, 185, 129, 95),
        5: QColor(245, 158, 11, 90),
        6: QColor(217, 70, 239, 95),
        7: QColor(244, 63, 94, 95),
    }

    TEXT_COLORS = {
        1: "#C4B5FD",
        2: "#EFF6FF",
        3: "#FFFFFF",
        4: "#DDD6FE",
        5: "#FFFBEB",
        6: "#FFFFFF",
        7: "#FFF1F2",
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
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet("background: transparent;")

    def set_state(self, state):
        self.state = state
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.state is None:
            painter.end()
            return

        grid = self.state.grid
        height, width = grid.shape

        padding = 22
        available_width = self.width() - padding * 2
        available_height = self.height() - padding * 2
        cell_size = min(available_width / width, available_height / height)

        grid_width = cell_size * width
        grid_height = cell_size * height
        offset_x = (self.width() - grid_width) / 2
        offset_y = (self.height() - grid_height) / 2

        # Frosted glass outer board container
        background_rect = QRectF(
            offset_x - 8,
            offset_y - 8,
            grid_width + 16,
            grid_height + 16,
        )
        board_grad = QLinearGradient(background_rect.topLeft(), background_rect.bottomRight())
        board_grad.setColorAt(0.0, QColor(26, 20, 52, 205))
        board_grad.setColorAt(1.0, QColor(12, 9, 26, 225))
        painter.setPen(QPen(QColor(167, 139, 250, 92), 1.2))
        painter.setBrush(QBrush(board_grad))
        painter.drawRoundedRect(background_rect, 14, 14)

        font = QFont("DejaVu Sans", max(8, int(cell_size * 0.27)))
        font.setBold(True)

        # Draw floor and obstacles
        for y in range(height):
            for x in range(width):
                cell_type = int(grid[y, x])
                rect = QRectF(
                    offset_x + x * cell_size + 2.2,
                    offset_y + y * cell_size + 2.2,
                    cell_size - 4.4,
                    cell_size - 4.4,
                )

                # Soft ambient glow behind special beacon/hazard tiles
                if cell_type in self.GLOW_CELLS:
                    cx = rect.center().x()
                    cy = rect.center().y()
                    gr = cell_size * 0.72
                    halo = QRadialGradient(QPointF(cx, cy), gr)
                    gc = QColor(self.GLOW_CELLS[cell_type])
                    halo.setColorAt(0.0, gc)
                    halo.setColorAt(1.0, QColor(gc.red(), gc.green(), gc.blue(), 0))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QBrush(halo))
                    painter.drawEllipse(QRectF(cx - gr, cy - gr, gr * 2, gr * 2))

                base_color = QColor(self.COLORS.get(cell_type, "#17122D"))
                if cell_type == 0:
                    base_color.setAlpha(175)
                    brush = QBrush(base_color)
                else:
                    tile_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
                    tile_grad.setColorAt(0.0, base_color.lighter(128))
                    tile_grad.setColorAt(1.0, base_color.darker(125))
                    brush = QBrush(tile_grad)

                border = self.BORDER_COLORS.get(cell_type, QColor(139, 92, 246, 40))
                painter.setPen(QPen(border, 1.0))
                painter.setBrush(brush)
                painter.drawRoundedRect(rect, 6.5, 6.5)

                if cell_type in self.LABELS:
                    painter.setPen(QColor(self.TEXT_COLORS.get(cell_type, "#FFFFFF")))
                    painter.setFont(font)
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.LABELS[cell_type])

        # Draw peer robots in multi-agent mode (glowing neon cyan orb)
        for idx, position in enumerate(sorted(getattr(self.state, "other_robots", ())), start=2):
            robot_x, robot_y = position
            draw_robot(
                painter,
                offset_x,
                offset_y,
                cell_size,
                robot_x,
                robot_y,
                "#06B6D4",
                f"R{idx}",
            )

        # Draw primary robot last (glowing electric violet orb)
        robot_x, robot_y = self.state.robot_position
        draw_robot(
            painter,
            offset_x,
            offset_y,
            cell_size,
            robot_x,
            robot_y,
            "#9333EA",
            "R1",
        )

        painter.end()
