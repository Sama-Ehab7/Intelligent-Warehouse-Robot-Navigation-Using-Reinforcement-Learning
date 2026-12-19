"""PySide6 Voice Controls panel connected to MFCC + GMM-HMM recognizer & TTS feedback."""

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)


class VoiceControls(QFrame):
    """Interactive PySide6 panel for two-way MFCC + GMM-HMM voice interaction."""

    voice_result_received = Signal(dict)
    voice_error_received = Signal(str)
    tts_message_received = Signal(str)

    def __init__(self, parent=None, on_toggle=None, on_listen=None, on_sample_wav=None):
        super().__init__(parent)
        self.on_toggle = on_toggle
        self.on_listen = on_listen
        self.on_sample_wav = on_sample_wav
        self.voice_enabled = False
        self.project_root = Path(__file__).resolve().parents[1]

        self.setStyleSheet("""
            QFrame {
                background-color: #26382B;
                border: 1px solid #455B45;
                border-radius: 10px;
            }
            QLabel {
                color: #E8EBDD;
                border: none;
                background: transparent;
            }
            QComboBox {
                background-color: #354A38;
                color: #F0F1E5;
                border: 1px solid #61785A;
                border-radius: 6px;
                padding: 5px 8px;
                font-size: 11px;
            }
            QPushButton {
                background-color: #35483A;
                color: #E8EBDD;
                border: 1px solid #536B51;
                border-radius: 6px;
                padding: 6px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #49634A;
                border-color: #B8CE9A;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(7)

        header = QHBoxLayout()
        title = QLabel("VOICE INTERACTION (MFCC + GMM-HMM)")
        title.setStyleSheet("color: #B8CE9A; font-size: 11px; font-weight: bold;")
        header.addWidget(title)
        layout.addLayout(header)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.toggle_button = QPushButton("ENABLE VOICE")
        self.toggle_button.clicked.connect(self._toggle_voice)
        btn_row.addWidget(self.toggle_button)

        self.listen_button = QPushButton("LISTEN (MIC)")
        self.listen_button.setEnabled(False)
        self.listen_button.clicked.connect(self._trigger_listen)
        btn_row.addWidget(self.listen_button)

        layout.addLayout(btn_row)

        sample_row = QHBoxLayout()
        sample_row.setSpacing(6)

        self.sample_combo = QComboBox()
        self._populate_sample_wavs()
        sample_row.addWidget(self.sample_combo, 1)

        self.sample_button = QPushButton("TEST WAV")
        self.sample_button.clicked.connect(self._trigger_sample_wav)
        sample_row.addWidget(self.sample_button)

        layout.addLayout(sample_row)

        self.status_label = QLabel("Voice: Disabled")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #A2B09F; font-size: 10px;")
        layout.addWidget(self.status_label)

    def _populate_sample_wavs(self):
        self.sample_combo.clear()
        data_dir = self.project_root / "data" / "voice_commands"
        if data_dir.is_dir():
            for cmd_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
                wavs = sorted(cmd_dir.glob("*.wav"))
                if wavs:
                    self.sample_combo.addItem(cmd_dir.name, str(wavs[0]))
        if self.sample_combo.count() == 0:
            self.sample_combo.addItem("(no WAV samples)", "")

    def _toggle_voice(self):
        self.set_voice_enabled(not self.voice_enabled)
        if callable(self.on_toggle):
            self.on_toggle(self.voice_enabled)

    def set_voice_enabled(self, enabled: bool):
        self.voice_enabled = bool(enabled)
        self.listen_button.setEnabled(self.voice_enabled)
        self.toggle_button.setText("DISABLE VOICE" if self.voice_enabled else "ENABLE VOICE")
        self.status_label.setText("Voice: Ready (MFCC + GMM-HMM)" if self.voice_enabled else "Voice: Disabled")

    def _trigger_listen(self):
        if not self.voice_enabled:
            return
        self.status_label.setText("Voice: Listening (2.2s) — speak now...")
        if callable(self.on_listen):
            self.on_listen()

    def _trigger_sample_wav(self):
        wav_path = self.sample_combo.currentData()
        if not wav_path:
            self.status_label.setText("Voice: No sample WAV available.")
            return
        if not self.voice_enabled:
            self.set_voice_enabled(True)
            if callable(self.on_toggle):
                self.on_toggle(True)
        if callable(self.on_sample_wav):
            self.on_sample_wav(wav_path)

    def set_status_message(self, text: str):
        self.status_label.setText(str(text))
