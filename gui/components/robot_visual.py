"""PySide6 robot visual renderer shared by WarehouseView."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPen


def draw_robot(painter, offset_x, offset_y, cell_size, x, y, color, label):
    """Draw a labeled circular robot glyph inside cell (x, y) using QPainter."""
    center_x = offset_x + (x + 0.5) * cell_size
    center_y = offset_y + (y + 0.5) * cell_size
    radius = cell_size * 0.34

    painter.setPen(QPen(QColor("#E8E9DF"), 2))
    painter.setBrush(QBrush(QColor(color)))
    painter.drawEllipse(
        QRectF(
            center_x - radius,
            center_y - radius,
            radius * 2,
            radius * 2,
        )
    )

    painter.setPen(QColor("#172019"))
    font = QFont("DejaVu Sans", max(7, int(cell_size * 0.19)))
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(
        QRectF(
            center_x - radius,
            center_y - radius,
            radius * 2,
            radius * 2,
        ),
        Qt.AlignmentFlag.AlignCenter,
        label,
    )
