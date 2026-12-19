"""Unit tests for genuine GMM-HMM training, Viterbi decoding, and command recognition."""

import numpy as np
import pytest

from voice.audio_preprocessing import DEFAULT_SAMPLE_RATE
from voice.command_manager import _synthesize_formant_fallback, generate_command_dataset
from voice.gmm_hmm_recognizer import GMMHMMCommandRecognizer, LeftToRightGMMHMM
from voice.mfcc_extractor import MFCCExtractor


def test_baum_welch_training_and_viterbi_decoding():
    extractor = MFCCExtractor(sample_rate=DEFAULT_SAMPLE_RATE, n_mfcc=13)
    seqs = [
        extractor.extract(_synthesize_formant_fallback("move up", rate_scale=s, seed=i))
        for i, s in enumerate((0.92, 1.0, 1.08))
    ]
    hmm = LeftToRightGMMHMM(n_states=4, n_mixtures=2, n_iter=8, seed=42)
    hmm.fit(seqs)

    assert len(hmm.training_log_likelihoods) == 8
    # Baum-Welch EM must improve (or converge non-decreasingly) over initial log-likelihood.
    assert hmm.training_log_likelihoods[-1] >= hmm.training_log_likelihoods[0] - 1e-3

    v_score, path = hmm.viterbi(seqs[0])
    assert np.isfinite(v_score)
    assert len(path) == len(seqs[0])
    # Left-to-right Bakis topology: decoded hidden states are monotonically non-decreasing.
    assert np.all(np.diff(path) >= 0)


def test_gmm_hmm_command_classification_unknown_rejection_and_persistence(tmp_path):
    subset = {
        "start": "start simulation",
        "pause": "pause simulation",
        "up": "move up",
        "down": "move down",
        "battery": "battery level",
    }
    data_dir = tmp_path / "voice_data"
    generate_command_dataset(
        output_dir=data_dir,
        commands=subset,
        samples_per_command=5,
        use_sapi_tts=False,
        seed=17,
    )

    rec = GMMHMMCommandRecognizer(n_states=4, n_mixtures=2, n_iter=10, seed=17)
    rec.fit_from_directory(data_dir)
    assert set(rec.commands) == set(subset.keys())

    # Test recognition on fresh noisy test audio per command
    correct = 0
    for cmd, phrase in subset.items():
        test_sig = _synthesize_formant_fallback(phrase, rate_scale=1.03, seed=999)
        res = rec.recognize_audio(test_sig, reject_unknown=True)
        if res["recognized"] and res["command"] == cmd:
            correct += 1
    assert correct >= 4

    # Silence and pure random noise must be rejected safely as unknown
    silence_res = rec.recognize_audio(np.zeros(4000, dtype=np.float32), reject_unknown=True)
    assert silence_res["recognized"] is False and silence_res["command"] == "unknown"

    rng = np.random.default_rng(123)
    noise_res = rec.recognize_audio(rng.normal(0.0, 0.5, size=8000).astype(np.float32), reject_unknown=True)
    assert noise_res["command"] == "unknown"

    # Save and reload trained GMM-HMM acoustic model
    model_file = tmp_path / "gmm_hmm.pkl"
    rec.save(model_file)
    loaded = GMMHMMCommandRecognizer.load(model_file)
    assert loaded.commands == rec.commands
    res_orig = rec.recognize_wav(data_dir / "start" / "start_01.wav")
    res_load = loaded.recognize_wav(data_dir / "start" / "start_01.wav")
    assert res_load["command"] == res_orig["command"] == "start"
    assert res_load["score"] == pytest.approx(res_orig["score"])

    # Live mic recordings often start with ~0.5s of quiet room hiss before speech begins
    hiss = rng.normal(0.0, 0.006, size=8000).astype(np.float32)
    spoken = _synthesize_formant_fallback("start simulation", rate_scale=1.0, seed=555)
    delayed = np.concatenate([hiss, spoken, hiss])
    res_delayed = loaded.recognize_audio(delayed, reject_unknown=True)
    assert res_delayed["recognized"] is True
    assert res_delayed["command"] == "start"
