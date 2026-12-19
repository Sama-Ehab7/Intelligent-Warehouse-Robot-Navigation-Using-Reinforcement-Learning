"""Midnight Violet Glassmorphism theme tokens and ambient glass canvas for PySide6 GUI."""

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QRadialGradient
from PySide6.QtWidgets import QGraphicsDropShadowEffect, QWidget


GLASS_CARD_QSS = """
    QFrame {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 rgba(48, 36, 86, 168),
            stop:0.55 rgba(23, 18, 44, 182),
            stop:1 rgba(15, 11, 30, 202)
        );
        border: 1px solid rgba(167, 139, 250, 74);
        border-top: 1px solid rgba(221, 214, 254, 128);
        border-radius: 15px;
    }
    QLabel {
        background: transparent;
        border: none;
    }
"""

GLASS_COMBO_QSS = """
    QComboBox {
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 rgba(54, 42, 92, 185),
            stop:1 rgba(24, 18, 46, 210)
        );
        color: #F5F3FF;
        border: 1px solid rgba(167, 139, 250, 82);
        border-top: 1px solid rgba(221, 214, 254, 118);
        border-radius: 10px;
        padding: 7px 12px;
        font-size: 11px;
        font-weight: 500;
    }
    QComboBox:hover {
        border: 1px solid #C4B5FD;
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 rgba(88, 56, 152, 200),
            stop:1 rgba(38, 24, 72, 215)
        );
    }
    QComboBox::drop-down {
        border: none;
        width: 24px;
    }
    QComboBox QAbstractItemView {
        background-color: #16102A;
        color: #F5F3FF;
        border: 1px solid rgba(167, 139, 250, 110);
        border-radius: 8px;
        selection-background-color: #7C3AED;
        selection-color: #FFFFFF;
        outline: none;
        padding: 4px;
    }
"""

GLASS_BUTTON_QSS = """
    QPushButton {
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 rgba(62, 48, 108, 178),
            stop:1 rgba(24, 18, 46, 208)
        );
        color: #F3F0FF;
        border: 1px solid rgba(167, 139, 250, 78);
        border-top: 1px solid rgba(221, 214, 254, 128);
        border-radius: 11px;
        padding: 7px 14px;
        font-size: 11px;
        font-weight: 600;
    }
    QPushButton:hover {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 rgba(139, 92, 246, 185),
            stop:1 rgba(91, 33, 182, 205)
        );
        border: 1px solid #DDD6FE;
        color: #FFFFFF;
    }
    QPushButton:pressed {
        background: rgba(76, 29, 149, 225);
        border: 1px solid #A78BFA;
    }
    QPushButton:disabled {
        background: rgba(24, 19, 42, 130);
        color: rgba(196, 181, 253, 80);
        border: 1px solid rgba(139, 92, 246, 35);
    }
    QPushButton:focus {
        outline: none;
    }
"""

PRIMARY_GLOW_BUTTON_QSS = """
    QPushButton {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 #A855F7,
            stop:0.55 #7C3AED,
            stop:1 #5B21B6
        );
        color: #FFFFFF;
        border: 1px solid #DDD6FE;
        border-radius: 11px;
        padding: 8px 16px;
        font-size: 11px;
        font-weight: 700;
    }
    QPushButton:hover {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 #C084FC,
            stop:0.55 #8B5CF6,
            stop:1 #6D28D9
        );
        border: 1px solid #F5F3FF;
    }
    QPushButton:pressed {
        background: #5B21B6;
        border: 1px solid #C4B5FD;
    }
    QPushButton:focus {
        outline: none;
    }
"""

ACCENT_AMBER_BUTTON_QSS = """
    QPushButton {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 rgba(217, 119, 6, 215),
            stop:0.55 rgba(180, 83, 9, 220),
            stop:1 rgba(124, 45, 18, 225)
        );
        color: #FEF3C7;
        border: 1px solid rgba(253, 224, 71, 175);
        border-radius: 11px;
        padding: 8px 14px;
        font-size: 11px;
        font-weight: 700;
    }
    QPushButton:hover {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 #F59E0B,
            stop:1 #B45309
        );
        color: #FFFFFF;
        border: 1px solid #FEF08A;
    }
    QPushButton:pressed {
        background: #92400E;
    }
    QPushButton:focus {
        outline: none;
    }
"""


def apply_neon_glow(widget, color=(139, 92, 246, 155), blur=22, offset_y=0):
    """Attach a soft purple/colored outer glow to hero glass buttons."""
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, offset_y)
    effect.setColor(QColor(*color))
    widget.setGraphicsEffect(effect)
    return effect


class GlassBackdropWidget(QWidget):
    """Cosmic dark obsidian canvas with soft violet/indigo aurora glows for real frosted-glass depth."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())

        # Deep obsidian-indigo base gradient
        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, QColor("#090616"))
        base.setColorAt(0.45, QColor("#0D091E"))
        base.setColorAt(1.0, QColor("#070512"))
        painter.fillRect(self.rect(), base)

        # Ambient nebula orb 1 (top-left electric violet)
        orb1 = QRadialGradient(QPointF(w * 0.14, h * 0.12), max(w, h) * 0.42)
        orb1.setColorAt(0.0, QColor(139, 92, 246, 95))
        orb1.setColorAt(0.45, QColor(109, 40, 217, 42))
        orb1.setColorAt(1.0, QColor(109, 40, 217, 0))
        painter.fillRect(self.rect(), orb1)

        # Ambient nebula orb 2 (right sidebar luminous magenta-violet glow)
        orb2 = QRadialGradient(QPointF(w * 0.86, h * 0.34), max(w, h) * 0.38)
        orb2.setColorAt(0.0, QColor(168, 85, 247, 82))
        orb2.setColorAt(0.5, QColor(91, 33, 182, 34))
        orb2.setColorAt(1.0, QColor(91, 33, 182, 0))
        painter.fillRect(self.rect(), orb2)

        # Ambient nebula orb 3 (bottom-center indigo mist)
        orb3 = QRadialGradient(QPointF(w * 0.48, h * 0.92), max(w, h) * 0.40)
        orb3.setColorAt(0.0, QColor(99, 102, 241, 68))
        orb3.setColorAt(0.5, QColor(67, 56, 202, 26))
        orb3.setColorAt(1.0, QColor(67, 56, 202, 0))
        painter.fillRect(self.rect(), orb3)

        painter.end()
