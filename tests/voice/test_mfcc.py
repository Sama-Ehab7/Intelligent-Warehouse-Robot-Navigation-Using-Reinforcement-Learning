"""Unit tests for audio preprocessing and MFCC feature extraction (Bonus Challenge 1)."""

import numpy as np

from voice.audio_preprocessing import (
    DEFAULT_SAMPLE_RATE,
    load_wav,
    normalize_signal,
    pre_emphasis,
    preprocess_audio,
    save_wav,
    trim_silence,
)
from voice.mfcc_extractor import MFCCExtractor, hz_to_mel, mel_to_hz


def _sine(freq, dur=0.4, sr=DEFAULT_SAMPLE_RATE):
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    return (0.8 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_mel_conversion_round_trip():
    freqs = np.array([100.0, 500.0, 1000.0, 4000.0])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(freqs)), freqs, rtol=1e-6)


def test_wav_save_load_and_preprocessing(tmp_path):
    sig = _sine(440.0, dur=0.3)
    padded = np.concatenate([np.zeros(1600, dtype=np.float32), sig, np.zeros(1600, dtype=np.float32)])
    wav_file = tmp_path / "tone.wav"
    save_wav(wav_file, padded, sample_rate=DEFAULT_SAMPLE_RATE)

    loaded, sr = load_wav(wav_file, target_sr=DEFAULT_SAMPLE_RATE)
    assert sr == DEFAULT_SAMPLE_RATE
    assert len(loaded) == len(padded)

    trimmed = trim_silence(loaded, sample_rate=sr)
    assert len(trimmed) < len(loaded)

    normed = normalize_signal(sig * 0.25)
    assert np.isclose(np.max(np.abs(normed)), 1.0, atol=1e-4)

    emph = pre_emphasis(sig, coeff=0.97)
    assert emph.shape == sig.shape
    cleaned = preprocess_audio(loaded, sample_rate=sr)
    assert np.all(np.isfinite(cleaned))


def test_mfcc_extraction_shape_finiteness_and_frequency_sensitivity():
    extractor = MFCCExtractor(sample_rate=DEFAULT_SAMPLE_RATE, n_mfcc=13, include_deltas=True)
    low_feat = extractor.extract(_sine(300.0, dur=0.4))
    high_feat = extractor.extract(_sine(2600.0, dur=0.4))

    assert low_feat.ndim == 2
    assert low_feat.shape[1] == 26  # 13 MFCC + 13 delta
    assert low_feat.shape[0] > 10
    assert np.all(np.isfinite(low_feat))
    assert np.all(np.isfinite(high_feat))

    # Distinct spectral content must produce genuinely distinct MFCC representations.
    extractor_raw = MFCCExtractor(sample_rate=DEFAULT_SAMPLE_RATE, n_mfcc=13, include_deltas=False, apply_cmn=False)
    mean_low = extractor_raw.extract(_sine(300.0, dur=0.4)).mean(axis=0)
    mean_high = extractor_raw.extract(_sine(2600.0, dur=0.4)).mean(axis=0)
    assert np.linalg.norm(mean_low - mean_high) > 5.0
