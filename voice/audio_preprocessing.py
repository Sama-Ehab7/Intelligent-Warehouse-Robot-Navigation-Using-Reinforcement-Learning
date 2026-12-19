"""Audio I/O, microphone capture, and preprocessing for Voice Commands (Bonus Challenge 1)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


DEFAULT_SAMPLE_RATE = 16000


class AudioInputError(RuntimeError):
    """Raised when microphone or audio file input cannot be captured."""


def load_wav(path, target_sr=DEFAULT_SAMPLE_RATE):
    """Load a PCM WAV file as mono float32 in [-1.0, 1.0], resampling if needed."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    with wave.open(str(file_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if target_sr is not None and sample_rate != target_sr and len(data) > 0:
        new_len = max(1, int(round(len(data) * float(target_sr) / float(sample_rate))))
        old_idx = np.linspace(0.0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0.0, len(data) - 1, num=new_len)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
        sample_rate = int(target_sr)

    return data.astype(np.float32), int(sample_rate)


def save_wav(path, signal, sample_rate=DEFAULT_SAMPLE_RATE):
    """Save a mono float signal in [-1.0, 1.0] as 16-bit PCM WAV."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(signal, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)

    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def is_microphone_available():
    """Return True if sounddevice detects at least one input audio device."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        return any(dev.get("max_input_channels", 0) > 0 for dev in devices)
    except Exception:
        return False


def record_microphone(duration=1.2, sample_rate=DEFAULT_SAMPLE_RATE):
    """Capture mono audio from the default microphone via sounddevice."""
    if duration <= 0:
        raise ValueError("duration must be positive")
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise AudioInputError("sounddevice is not installed") from exc

    try:
        num_samples = int(round(duration * sample_rate))
        recording = sd.rec(
            num_samples,
            samplerate=int(sample_rate),
            channels=1,
            dtype="float32",
        )
        sd.wait()
        return recording.reshape(-1).astype(np.float32), int(sample_rate)
    except Exception as exc:
        raise AudioInputError(f"Microphone capture failed: {exc}") from exc


def remove_dc_offset(signal):
    arr = np.asarray(signal, dtype=np.float32)
    if arr.size == 0:
        return arr
    return arr - float(np.mean(arr))


def normalize_signal(signal, eps=1e-8):
    arr = np.asarray(signal, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / peak


def trim_silence(signal, sample_rate=DEFAULT_SAMPLE_RATE, threshold_ratio=0.05, frame_ms=20.0):
    """Energy-based Voice Activity Detection (VAD) trimming leading/trailing silence."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.size == 0:
        return arr

    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    n_frames = max(1, int(np.ceil(len(arr) / frame_len)))
    energies = np.array(
        [
            float(np.sqrt(np.mean(arr[i * frame_len : (i + 1) * frame_len] ** 2)))
            for i in range(n_frames)
        ],
        dtype=np.float32,
    )
    max_energy = float(np.max(energies)) if energies.size else 0.0
    if max_energy < 1e-6:
        return arr

    active = np.where(energies >= max_energy * threshold_ratio)[0]
    if active.size == 0:
        return arr

    start = max(0, int(active[0] - 1) * frame_len)
    end = min(len(arr), int(active[-1] + 2) * frame_len)
    trimmed = arr[start:end]
    return trimmed if trimmed.size >= frame_len else arr


def pre_emphasis(signal, coeff=0.97):
    """Apply first-order pre-emphasis filter y[n] = x[n] - coeff * x[n-1]."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.size <= 1:
        return arr
    return np.append(arr[0], arr[1:] - coeff * arr[:-1]).astype(np.float32)


def preprocess_audio(signal, sample_rate=DEFAULT_SAMPLE_RATE, pre_emphasis_coeff=0.97):
    """Full audio preprocessing pipeline: DC removal -> normalization -> VAD trim -> pre-emphasis."""
    cleaned = remove_dc_offset(signal)
    cleaned = normalize_signal(cleaned)
    cleaned = trim_silence(cleaned, sample_rate=sample_rate)
    cleaned = pre_emphasis(cleaned, coeff=pre_emphasis_coeff)
    return cleaned
