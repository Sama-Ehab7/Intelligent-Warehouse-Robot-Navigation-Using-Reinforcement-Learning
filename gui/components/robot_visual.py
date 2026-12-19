"""PySide6 glowing glassmorphic robot orb renderer shared by WarehouseView."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPen, QRadialGradient


def draw_robot(painter, offset_x, offset_y, cell_size, x, y, color, label):
    """Draw a glowing 3D glassmorphic robot orb with soft neon halo inside cell (x, y)."""
    center_x = offset_x + (x + 0.5) * cell_size
    center_y = offset_y + (y + 0.5) * cell_size
    radius = cell_size * 0.35

    base_color = QColor(color)
    halo_radius = radius * 1.65

    # Soft outer neon aura halo
    halo = QRadialGradient(QPointF(center_x, center_y), halo_radius)
    glow_inner = QColor(base_color)
    glow_inner.setAlpha(140)
    glow_outer = QColor(base_color)
    glow_outer.setAlpha(0)
    halo.setColorAt(0.0, glow_inner)
    halo.setColorAt(0.6, QColor(base_color.red(), base_color.green(), base_color.blue(), 48))
    halo.setColorAt(1.0, glow_outer)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(halo))
    painter.drawEllipse(
        QRectF(
            center_x - halo_radius,
            center_y - halo_radius,
            halo_radius * 2,
            halo_radius * 2,
        )
    )

    # 3D glass sphere body with top-left specular highlight
    orb_grad = QRadialGradient(
        QPointF(center_x - radius * 0.32, center_y - radius * 0.32),
        radius * 1.45,
    )
    orb_grad.setColorAt(0.0, base_color.lighter(155))
    orb_grad.setColorAt(0.55, base_color)
    orb_grad.setColorAt(1.0, base_color.darker(155))

    rim_color = base_color.lighter(175)
    rim_color.setAlpha(235)
    painter.setPen(QPen(rim_color, 1.8))
    painter.setBrush(QBrush(orb_grad))
    painter.drawEllipse(
        QRectF(
            center_x - radius,
            center_y - radius,
            radius * 2,
            radius * 2,
        )
    )

    # Crisp label
    painter.setPen(QColor("#FFFFFF"))
    font = QFont("DejaVu Sans", max(7, int(cell_size * 0.20)))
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
