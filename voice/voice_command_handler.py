"""Voice command handler linking MFCC + GMM-HMM recognition to simulation actions & TTS."""

from __future__ import annotations

import threading
from pathlib import Path

from environment.actions import Action
from voice.audio_preprocessing import (
    AudioInputError,
    DEFAULT_SAMPLE_RATE,
    is_microphone_available,
    load_wav,
    record_microphone,
)
from voice.gmm_hmm_recognizer import GMMHMMCommandRecognizer
from voice.speech_feedback import SpeechFeedbackManager


MOVEMENT_COMMAND_MAP = {
    "up": Action.UP,
    "down": Action.DOWN,
    "left": Action.LEFT,
    "right": Action.RIGHT,
    "wait": Action.WAIT,
    "recharge": Action.RECHARGE,
}

AGENT_COMMAND_MAP = {
    "q_learning": "Q-Learning",
    "sarsa": "SARSA",
    "expected_sarsa": "Expected SARSA",
    "ensemble": "Ensemble",
}


class VoiceCommandHandler:
    """Translates audio signals -> MFCC + GMM-HMM command -> warehouse simulation actions + TTS."""

    def __init__(
        self,
        recognizer: GMMHMMCommandRecognizer | None = None,
        feedback: SpeechFeedbackManager | None = None,
        callbacks: dict | None = None,
        model_path: str | Path = "models/voice_gmm_hmm.pkl",
    ):
        self.recognizer = recognizer
        if self.recognizer is None and Path(model_path).is_file():
            self.recognizer = GMMHMMCommandRecognizer.load(model_path)

        self.feedback = feedback or SpeechFeedbackManager(enabled=True, speak_audio=False)
        self.callbacks = dict(callbacks or {})
        self.enabled = False
        self.command_history = []
        self._listen_thread = None

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)
        self.feedback.set_enabled(self.enabled)

    def register_callbacks(self, **callbacks):
        self.callbacks.update(callbacks)

    def recognize_audio_only(self, signal, sample_rate=DEFAULT_SAMPLE_RATE):
        """Recognize an audio signal via MFCC + GMM-HMM without executing GUI/env callbacks."""
        if self.recognizer is None:
            raise RuntimeError("No trained GMM-HMM voice recognizer is loaded")
        return self.recognizer.recognize_audio(signal, sample_rate=sample_rate, reject_unknown=True)

    def execute_recognized_result(self, result: dict):
        """Execute callbacks for a pre-recognized MFCC + GMM-HMM result (call on GUI main thread)."""
        command = result["command"]
        recognized = bool(result["recognized"])
        execution = self.execute_command(command, recognized=recognized)
        record = {
            "command": command,
            "recognized": recognized,
            "score": result.get("score"),
            "margin": result.get("margin"),
            "reason": result.get("reason"),
            "best_candidate": result.get("best_candidate"),
            "executed": execution["executed"],
            "detail": execution["detail"],
        }
        self.command_history.append(record)
        return record

    def process_audio(self, signal, sample_rate=DEFAULT_SAMPLE_RATE):
        """Recognize an audio signal via MFCC + GMM-HMM and execute the mapped simulation action."""
        result = self.recognize_audio_only(signal, sample_rate=sample_rate)
        return self.execute_recognized_result(result)

    def process_wav_file(self, wav_path):
        """Load a WAV audio sample, classify with MFCC + GMM-HMM, and execute."""
        signal, sr = load_wav(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
        return self.process_audio(signal, sample_rate=sr)

    def listen_once_async(self, duration=1.2, on_result=None, on_error=None, execute_on_worker=True):
        """Capture one microphone command on a background thread so GUI/simulation never blocks.

        GUI callers should pass `execute_on_worker=False` and invoke
        `execute_recognized_result(result)` on the Qt main thread inside `on_result`
        so PySide6 widgets are never mutated from a worker thread.
        """
        if self._listen_thread is not None and self._listen_thread.is_alive():
            return False

        def _worker():
            try:
                if not is_microphone_available():
                    raise AudioInputError(
                        "No microphone input device detected. Use sample WAV voice command playback instead."
                    )
                signal, sr = record_microphone(duration=duration, sample_rate=DEFAULT_SAMPLE_RATE)
                if execute_on_worker:
                    result = self.process_audio(signal, sample_rate=sr)
                else:
                    result = self.recognize_audio_only(signal, sample_rate=sr)
                    result["_pending_execution"] = True
                if callable(on_result):
                    on_result(result)
            except Exception as exc:
                self.feedback.speak(f"Voice capture error: {exc}")
                if callable(on_error):
                    on_error(str(exc))

        self._listen_thread = threading.Thread(target=_worker, name="VoiceListenWorker", daemon=True)
        self._listen_thread.start()
        return True

    def execute_command(self, command: str, recognized: bool = True):
        """Dispatch a recognized voice command to simulation/GUI callbacks safely."""
        if not recognized or command == "unknown":
            self.feedback.announce_command("unknown", recognized=False)
            return {"executed": False, "detail": "unknown_command_rejected"}

        if command in MOVEMENT_COMMAND_MAP:
            cb = self.callbacks.get("perform_action")
            if callable(cb):
                cb(MOVEMENT_COMMAND_MAP[command])
                return {"executed": True, "detail": f"action:{MOVEMENT_COMMAND_MAP[command].name}"}
            return {"executed": False, "detail": "missing_perform_action_callback"}

        if command in AGENT_COMMAND_MAP:
            cb = self.callbacks.get("select_agent")
            agent_name = AGENT_COMMAND_MAP[command]
            if callable(cb):
                cb(agent_name)
                self.feedback.speak(f"Switched active agent to {agent_name}.")
                return {"executed": True, "detail": f"agent:{agent_name}"}
            return {"executed": False, "detail": "missing_select_agent_callback"}

        direct_map = {
            "start": ("start_simulation", "Starting simulation."),
            "pause": ("pause_simulation", "Simulation paused."),
            "resume": ("resume_simulation", "Resuming simulation."),
            "reset": ("reset_episode", "Episode reset."),
            "status": ("report_status", None),
            "battery": ("report_battery", None),
        }
        if command in direct_map:
            cb_name, spoken = direct_map[command]
            cb = self.callbacks.get(cb_name)
            if callable(cb):
                cb()
                if spoken:
                    self.feedback.speak(spoken)
                return {"executed": True, "detail": cb_name}
            return {"executed": False, "detail": f"missing_{cb_name}_callback"}

        self.feedback.announce_command(command, recognized=False)
        return {"executed": False, "detail": f"unsupported_command:{command}"}
