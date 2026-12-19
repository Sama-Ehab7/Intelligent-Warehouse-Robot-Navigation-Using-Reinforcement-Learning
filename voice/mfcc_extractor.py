"""MFCC (Mel-Frequency Cepstral Coefficients) feature extraction (Bonus Challenge 1)."""

from __future__ import annotations

import numpy as np

from voice.audio_preprocessing import DEFAULT_SAMPLE_RATE, preprocess_audio


def dct_type2_ortho(x, n_out=None):
    """Exact orthonormal Type-II Discrete Cosine Transform along axis=1 in pure NumPy."""
    arr = np.asarray(x, dtype=np.float64)
    n_in = arr.shape[1]
    k_max = n_in if n_out is None else int(n_out)
    n = np.arange(n_in, dtype=np.float64)[None, :]
    k = np.arange(k_max, dtype=np.float64)[:, None]
    basis = np.cos(np.pi / n_in * (n + 0.5) * k)
    scale = np.full((k_max, 1), np.sqrt(2.0 / n_in), dtype=np.float64)
    scale[0, 0] = np.sqrt(1.0 / n_in)
    return arr @ (basis * scale).T


def hz_to_mel(freq_hz):
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


class MFCCExtractor:
    """Traditional DSP Mel-Frequency Cepstral Coefficient extractor with Delta features."""

    def __init__(
        self,
        sample_rate=DEFAULT_SAMPLE_RATE,
        n_mfcc=13,
        n_filters=26,
        n_fft=512,
        frame_ms=25.0,
        hop_ms=10.0,
        low_freq=80.0,
        high_freq=None,
        include_deltas=True,
        apply_cmn=True,
    ):
        self.sample_rate = int(sample_rate)
        self.n_mfcc = int(n_mfcc)
        self.n_filters = int(n_filters)
        self.n_fft = int(n_fft)
        self.frame_ms = float(frame_ms)
        self.hop_ms = float(hop_ms)
        self.low_freq = float(low_freq)
        self.high_freq = float(high_freq) if high_freq is not None else self.sample_rate / 2.0
        self.include_deltas = bool(include_deltas)
        self.apply_cmn = bool(apply_cmn)

        self.frame_length = max(16, int(round(self.sample_rate * self.frame_ms / 1000.0)))
        self.frame_step = max(8, int(round(self.sample_rate * self.hop_ms / 1000.0)))
        self.filterbank = self._build_mel_filterbank()

    @property
    def feature_dim(self):
        return self.n_mfcc * 2 if self.include_deltas else self.n_mfcc

    def _build_mel_filterbank(self):
        low_mel = hz_to_mel(self.low_freq)
        high_mel = hz_to_mel(self.high_freq)
        mel_points = np.linspace(low_mel, high_mel, self.n_filters + 2)
        hz_points = mel_to_hz(mel_points)
        bins = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)
        bins = np.clip(bins, 0, self.n_fft // 2)

        fbank = np.zeros((self.n_filters, self.n_fft // 2 + 1), dtype=np.float64)
        for m in range(1, self.n_filters + 1):
            left, center, right = bins[m - 1], bins[m], bins[m + 1]
            if center == left:
                center = min(self.n_fft // 2, left + 1)
            if right <= center:
                right = min(self.n_fft // 2, center + 1)
            for k in range(left, center):
                fbank[m - 1, k] = (k - left) / max(1, center - left)
            for k in range(center, right):
                fbank[m - 1, k] = (right - k) / max(1, right - center)
            if fbank[m - 1].sum() == 0 and center <= self.n_fft // 2:
                fbank[m - 1, center] = 1.0
        return fbank

    def _frame_signal(self, signal):
        arr = np.asarray(signal, dtype=np.float64)
        if arr.size < self.frame_length:
            arr = np.pad(arr, (0, self.frame_length - arr.size), mode="constant")

        num_frames = 1 + int(np.ceil((len(arr) - self.frame_length) / self.frame_step))
        pad_len = (num_frames - 1) * self.frame_step + self.frame_length
        padded = np.pad(arr, (0, max(0, pad_len - len(arr))), mode="constant")

        indices = (
            np.arange(self.frame_length)[None, :]
            + np.arange(num_frames)[:, None] * self.frame_step
        )
        frames = padded[indices]
        window = np.hamming(self.frame_length)
        return frames * window[None, :]

    @staticmethod
    def compute_deltas(features, n=2):
        """Compute first-order regression delta features over frame sequence."""
        num_frames = features.shape[0]
        if num_frames <= 1:
            return np.zeros_like(features)
        padded = np.pad(features, ((n, n), (0, 0)), mode="edge")
        denom = 2.0 * sum(i * i for i in range(1, n + 1))
        deltas = np.zeros_like(features)
        for t in range(num_frames):
            acc = np.zeros(features.shape[1], dtype=np.float64)
            for step in range(1, n + 1):
                acc += step * (padded[t + n + step] - padded[t + n - step])
            deltas[t] = acc / denom
        return deltas

    def extract(self, signal, sample_rate=None, preprocess=True):
        """Extract MFCC (and optional delta) matrix of shape (num_frames, feature_dim)."""
        sr = int(sample_rate or self.sample_rate)
        arr = preprocess_audio(signal, sample_rate=sr) if preprocess else np.asarray(signal, dtype=np.float64)
        frames = self._frame_signal(arr)

        mag_spec = np.abs(np.fft.rfft(frames, n=self.n_fft))
        power_spec = (1.0 / self.n_fft) * (mag_spec ** 2)

        filter_energies = np.dot(power_spec, self.filterbank.T)
        filter_energies = np.maximum(filter_energies, 1e-12)
        log_energies = np.log(filter_energies)

        mfcc = dct_type2_ortho(log_energies, n_out=self.n_mfcc)
        if self.apply_cmn and mfcc.shape[0] > 1:
            mfcc = mfcc - np.mean(mfcc, axis=0, keepdims=True)

        if self.include_deltas:
            deltas = self.compute_deltas(mfcc)
            features = np.hstack([mfcc, deltas])
        else:
            features = mfcc

        return features.astype(np.float64)
