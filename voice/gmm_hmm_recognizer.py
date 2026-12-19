"""Genuine Continuous Diagonal-Covariance GMM-HMM Speech Recognizer (Bonus Challenge 1)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from voice.audio_preprocessing import DEFAULT_SAMPLE_RATE, load_wav, remove_dc_offset, trim_silence
from voice.mfcc_extractor import MFCCExtractor


LOG_ZERO = -1e30


def logsumexp(arr, axis=None, keepdims=False):
    """Numerically stable log-sum-exp in pure NumPy."""
    a = np.asarray(arr, dtype=np.float64)
    max_val = np.max(a, axis=axis, keepdims=True)
    # Guard against all -inf slices
    finite_max = np.where(np.isfinite(max_val), max_val, 0.0)
    summed = np.sum(np.exp(a - finite_max), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = finite_max + np.log(summed)
    if not keepdims and axis is not None:
        out = np.squeeze(out, axis=axis)
    elif not keepdims and axis is None:
        out = float(np.squeeze(out))
    return out


class GaussianMixtureEmission:
    """Diagonal-covariance Gaussian Mixture Model for one HMM state's emission distribution."""

    def __init__(self, n_components=2, min_var=1e-2):
        self.n_components = int(n_components)
        self.min_var = float(min_var)
        self.weights = None
        self.means = None
        self.variances = None

    def initialize(self, frames, rng):
        """Initialize GMM components from state frames using seeded K-means++ style seeding."""
        frames = np.asarray(frames, dtype=np.float64)
        n_samples, dim = frames.shape
        k = self.n_components

        if n_samples < k:
            idx = rng.integers(0, max(1, n_samples), size=k)
            means = frames[idx].copy() if n_samples > 0 else np.zeros((k, dim))
        else:
            # Deterministic/seeded spread initialization + 5 K-means steps
            idx = rng.choice(n_samples, size=k, replace=False)
            means = frames[idx].copy()
            for _ in range(5):
                dists = np.sum((frames[:, None, :] - means[None, :, :]) ** 2, axis=2)
                labels = np.argmin(dists, axis=1)
                for m in range(k):
                    members = frames[labels == m]
                    if len(members) > 0:
                        means[m] = members.mean(axis=0)

        global_var = np.var(frames, axis=0) if n_samples > 1 else np.ones(dim)
        global_var = np.maximum(global_var, self.min_var)

        self.means = means
        self.variances = np.tile(global_var[None, :], (k, 1))
        self.weights = np.full(k, 1.0 / k, dtype=np.float64)

    def component_log_probs(self, frames):
        """Compute log(w_m * N(x_t | mu_m, var_m)) of shape (T, M)."""
        frames = np.asarray(frames, dtype=np.float64)
        dim = frames.shape[1]
        log_weights = np.log(np.maximum(self.weights, 1e-12))
        var = np.maximum(self.variances, self.min_var)
        log_det = np.sum(np.log(2.0 * np.pi * var), axis=1)  # (M,)
        diff = frames[:, None, :] - self.means[None, :, :]   # (T, M, D)
        quad = np.sum((diff ** 2) / var[None, :, :], axis=2) # (T, M)
        return log_weights[None, :] - 0.5 * (log_det[None, :] + quad)

    def log_prob(self, frames):
        """Compute marginal GMM log-likelihood log P(x_t | state) of shape (T,)."""
        comp = self.component_log_probs(frames)
        return logsumexp(comp, axis=1)


class LeftToRightGMMHMM:
    """Continuous-observation Left-to-Right (Bakis) GMM-HMM trained via Baum-Welch EM."""

    def __init__(self, n_states=5, n_mixtures=2, n_iter=12, min_var=0.25, seed=42):
        self.n_states = int(n_states)
        self.n_mixtures = int(n_mixtures)
        self.n_iter = int(n_iter)
        self.min_var = float(min_var)
        self.seed = int(seed)

        self.log_startprob = None
        self.log_transmat = None
        self.emissions = [
            GaussianMixtureEmission(n_components=self.n_mixtures, min_var=self.min_var)
            for _ in range(self.n_states)
        ]
        self.training_log_likelihoods = []

    def _initialize_parameters(self, sequences):
        rng = np.random.default_rng(self.seed)

        # Left-to-right initial state distribution (starts in state 0)
        startprob = np.full(self.n_states, 1e-6, dtype=np.float64)
        startprob[0] = 1.0 - 1e-6 * (self.n_states - 1)
        self.log_startprob = np.log(startprob)

        # Left-to-right Bakis transition matrix (self-loop + next state)
        transmat = np.zeros((self.n_states, self.n_states), dtype=np.float64)
        for i in range(self.n_states - 1):
            transmat[i, i] = 0.65
            transmat[i, i + 1] = 0.35
        transmat[self.n_states - 1, self.n_states - 1] = 1.0
        with np.errstate(divide="ignore"):
            self.log_transmat = np.where(transmat > 0, np.log(transmat), LOG_ZERO)

        # Equal-time segmental initialization for each state's GMM
        state_buckets = [[] for _ in range(self.n_states)]
        for seq in sequences:
            splits = np.array_split(seq, self.n_states)
            for i, chunk in enumerate(splits):
                if len(chunk) > 0:
                    state_buckets[i].append(chunk)

        all_frames = np.vstack(sequences)
        for i in range(self.n_states):
            frames = np.vstack(state_buckets[i]) if state_buckets[i] else all_frames
            self.emissions[i].initialize(frames, rng)

    def _emission_log_matrix(self, seq):
        """Return log B[t, i] = log P(o_t | state=i) of shape (T, N)."""
        T = seq.shape[0]
        log_B = np.empty((T, self.n_states), dtype=np.float64)
        for i in range(self.n_states):
            log_B[:, i] = self.emissions[i].log_prob(seq)
        return log_B

    def _forward(self, log_B):
        """Log-space Forward algorithm returning log_alpha (T, N) and total log-likelihood."""
        T, N = log_B.shape
        log_alpha = np.full((T, N), LOG_ZERO, dtype=np.float64)
        log_alpha[0] = self.log_startprob + log_B[0]
        for t in range(1, T):
            # log_alpha[t, j] = log_B[t, j] + logsumexp_i(log_alpha[t-1, i] + log_transmat[i, j])
            prev = log_alpha[t - 1][:, None] + self.log_transmat
            log_alpha[t] = log_B[t] + logsumexp(prev, axis=0)
        return log_alpha, float(logsumexp(log_alpha[-1]))

    def _backward(self, log_B):
        """Log-space Backward algorithm returning log_beta (T, N)."""
        T, N = log_B.shape
        log_beta = np.full((T, N), LOG_ZERO, dtype=np.float64)
        log_beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            nxt = self.log_transmat + (log_B[t + 1] + log_beta[t + 1])[None, :]
            log_beta[t] = logsumexp(nxt, axis=1)
        return log_beta

    def score(self, seq):
        """Return exact Forward log-likelihood log P(O | lambda)."""
        seq = np.asarray(seq, dtype=np.float64)
        log_B = self._emission_log_matrix(seq)
        _, ll = self._forward(log_B)
        return ll

    def normalized_score(self, seq):
        """Return per-frame average log-likelihood log P(O | lambda) / T."""
        seq = np.asarray(seq, dtype=np.float64)
        return self.score(seq) / max(1, seq.shape[0])

    def viterbi(self, seq):
        """Return (best_log_prob, best_state_path) via log-space Viterbi decoding."""
        seq = np.asarray(seq, dtype=np.float64)
        log_B = self._emission_log_matrix(seq)
        T, N = log_B.shape
        delta = np.full((T, N), LOG_ZERO, dtype=np.float64)
        psi = np.zeros((T, N), dtype=int)

        delta[0] = self.log_startprob + log_B[0]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + self.log_transmat
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = np.max(scores, axis=0) + log_B[t]

        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return float(delta[-1, path[-1]]), path

    def fit(self, sequences):
        """Train GMM-HMM parameters with Baum-Welch EM over a list of MFCC sequences."""
        sequences = [np.asarray(s, dtype=np.float64) for s in sequences if len(s) > 0]
        if not sequences:
            raise ValueError("At least one non-empty feature sequence is required")

        dim = sequences[0].shape[1]
        self._initialize_parameters(sequences)
        self.training_log_likelihoods = []

        for _ in range(self.n_iter):
            total_ll = 0.0
            start_acc = np.full(self.n_states, 1e-6, dtype=np.float64)
            trans_acc = np.zeros((self.n_states, self.n_states), dtype=np.float64)

            comp_weight_acc = [np.full(self.n_mixtures, 1e-6) for _ in range(self.n_states)]
            comp_mean_acc = [np.zeros((self.n_mixtures, dim)) for _ in range(self.n_states)]
            comp_sq_acc = [np.zeros((self.n_mixtures, dim)) for _ in range(self.n_states)]

            # E-step across all training utterances
            for seq in sequences:
                T = seq.shape[0]
                log_B = self._emission_log_matrix(seq)
                log_alpha, seq_ll = self._forward(log_B)
                log_beta = self._backward(log_B)
                total_ll += seq_ll

                log_gamma = log_alpha + log_beta - seq_ll
                gamma = np.exp(np.clip(log_gamma, -50.0, 0.0))
                start_acc += gamma[0]

                # Expected transitions xi
                for t in range(T - 1):
                    log_xi = (
                        log_alpha[t][:, None]
                        + self.log_transmat
                        + log_B[t + 1][None, :]
                        + log_beta[t + 1][None, :]
                        - seq_ll
                    )
                    trans_acc += np.exp(np.clip(log_xi, -50.0, 0.0))

                # Expected GMM component responsibilities per state
                for i in range(self.n_states):
                    comp_lp = self.emissions[i].component_log_probs(seq)  # (T, M)
                    log_post = comp_lp - logsumexp(comp_lp, axis=1, keepdims=True)
                    resp = gamma[:, i : i + 1] * np.exp(np.clip(log_post, -50.0, 0.0))  # (T, M)
                    comp_weight_acc[i] += np.sum(resp, axis=0)
                    comp_mean_acc[i] += resp.T @ seq
                    comp_sq_acc[i] += resp.T @ (seq ** 2)

            self.training_log_likelihoods.append(total_ll / len(sequences))

            # M-step: update start probabilities, left-to-right transitions, and GMM parameters
            startprob = start_acc / np.sum(start_acc)
            self.log_startprob = np.log(np.maximum(startprob, 1e-12))

            # Keep strict left-to-right sparsity mask
            for i in range(self.n_states):
                allowed = [i] if i == self.n_states - 1 else [i, i + 1]
                row_sum = sum(trans_acc[i, j] for j in allowed) + 1e-6 * len(allowed)
                new_row = np.full(self.n_states, LOG_ZERO, dtype=np.float64)
                for j in allowed:
                    prob = (trans_acc[i, j] + 1e-6) / row_sum
                    new_row[j] = np.log(max(prob, 1e-12))
                self.log_transmat[i] = new_row

            for i in range(self.n_states):
                w = comp_weight_acc[i]
                total_w = np.sum(w)
                if total_w > 1e-5:
                    new_weights = w / total_w
                    new_means = comp_mean_acc[i] / w[:, None]
                    new_vars = (comp_sq_acc[i] / w[:, None]) - (new_means ** 2)
                    self.emissions[i].weights = np.maximum(new_weights, 1e-6)
                    self.emissions[i].weights /= np.sum(self.emissions[i].weights)
                    self.emissions[i].means = new_means
                    self.emissions[i].variances = np.maximum(new_vars, self.min_var)

        return self


class GMMHMMCommandRecognizer:
    """Isolated voice command recognizer using MFCC + per-command GMM-HMM models."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        n_states=5,
        n_mixtures=2,
        n_iter=12,
        n_mfcc=13,
        sample_rate=DEFAULT_SAMPLE_RATE,
        min_var=0.25,
        rejection_std_factor=3.5,
        threshold_floor=20.0,
        min_margin=0.5,
        min_energy_rms=0.005,
        seed=42,
    ):
        self.n_states = int(n_states)
        self.n_mixtures = int(n_mixtures)
        self.n_iter = int(n_iter)
        self.sample_rate = int(sample_rate)
        self.min_var = float(min_var)
        self.rejection_std_factor = float(rejection_std_factor)
        self.threshold_floor = float(threshold_floor)
        self.min_margin = float(min_margin)
        self.min_energy_rms = float(min_energy_rms)
        self.seed = int(seed)
        self.extractor = MFCCExtractor(sample_rate=self.sample_rate, n_mfcc=n_mfcc)
        self.models: dict[str, LeftToRightGMMHMM] = {}
        self.class_thresholds: dict[str, float] = {}

    @property
    def commands(self):
        return sorted(self.models.keys())

    def fit_from_audio(self, command_waveforms: dict[str, list[np.ndarray]]):
        """Train one GMM-HMM per command from lists of raw audio waveforms."""
        if not command_waveforms:
            raise ValueError("command_waveforms cannot be empty")

        self.models = {}
        self.class_thresholds = {}

        for idx, (command, wav_list) in enumerate(sorted(command_waveforms.items())):
            feature_seqs = [
                self.extractor.extract(sig, sample_rate=self.sample_rate, preprocess=True)
                for sig in wav_list
            ]
            hmm = LeftToRightGMMHMM(
                n_states=self.n_states,
                n_mixtures=self.n_mixtures,
                n_iter=self.n_iter,
                min_var=self.min_var,
                seed=self.seed + idx * 13,
            )
            hmm.fit(feature_seqs)
            self.models[command] = hmm

            train_scores = np.array([hmm.normalized_score(seq) for seq in feature_seqs], dtype=float)
            mean_s = float(np.mean(train_scores))
            std_s = max(float(np.std(train_scores)), 2.5)
            self.class_thresholds[command] = mean_s - max(
                self.rejection_std_factor * std_s, self.threshold_floor
            )

        return self

    def fit_from_directory(self, data_dir):
        """Load WAV samples organized as data_dir/<command_name>/*.wav and train GMM-HMMs."""
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Voice dataset directory not found: {root}")

        dataset = {}
        for cmd_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            wav_files = sorted(cmd_dir.glob("*.wav"))
            if wav_files:
                dataset[cmd_dir.name] = [
                    load_wav(w, target_sr=self.sample_rate)[0] for w in wav_files
                ]
        if not dataset:
            raise ValueError(f"No command WAV files found in {root}")
        return self.fit_from_audio(dataset)

    def recognize_audio(self, signal, sample_rate=None, reject_unknown=True):
        """Classify an audio waveform using MFCC + GMM-HMM log-likelihood decoding."""
        if not self.models:
            raise RuntimeError("GMMHMMCommandRecognizer is not trained")

        sr = int(sample_rate or self.sample_rate)
        arr = np.asarray(signal, dtype=np.float32)
        if arr.size < 400:
            return {
                "command": "unknown",
                "recognized": False,
                "reason": "silence_or_too_short",
                "score": float("-inf"),
                "margin": 0.0,
                "scores": {},
            }

        # Trim leading/trailing silence before energy & spectral checks so live mic recordings
        # with a brief pre-speech pause are evaluated on the active spoken segment.
        centered = remove_dc_offset(arr)
        active = trim_silence(centered, sample_rate=sr, threshold_ratio=0.10)
        rms = float(np.sqrt(np.mean(active ** 2))) if active.size > 0 else 0.0
        if active.size < 400 or rms < self.min_energy_rms:
            return {
                "command": "unknown",
                "recognized": False,
                "reason": "silence_or_too_short",
                "score": float("-inf"),
                "margin": 0.0,
                "scores": {},
            }

        if reject_unknown:
            # Wiener spectral flatness on the highest-energy window rejects broadband white/static noise (>0.35)
            win_len = min(len(active), 4096)
            if len(active) > win_len:
                step = max(256, win_len // 4)
                best_start = 0
                best_energy = -1.0
                for start in range(0, len(active) - win_len + 1, step):
                    seg = active[start : start + win_len]
                    e = float(np.mean(seg ** 2))
                    if e > best_energy:
                        best_energy = e
                        best_start = start
                flat_seg = active[best_start : best_start + win_len]
            else:
                flat_seg = active
            spec_power = np.abs(np.fft.rfft(flat_seg)) ** 2 + 1e-12
            spectral_flatness = float(np.exp(np.mean(np.log(spec_power))) / np.mean(spec_power))
            if spectral_flatness > 0.35:
                return {
                    "command": "unknown",
                    "recognized": False,
                    "reason": "non_speech_noise",
                    "spectral_flatness": spectral_flatness,
                    "score": float("-inf"),
                    "margin": 0.0,
                    "scores": {},
                }

        features = self.extractor.extract(arr, sample_rate=sr, preprocess=True)
        scores = {cmd: hmm.normalized_score(features) for cmd, hmm in self.models.items()}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cmd, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else float("-inf")
        margin = float(best_score - second_score) if np.isfinite(second_score) else float("inf")

        threshold = self.class_thresholds.get(best_cmd, -1e9)
        min_margin = float(getattr(self, "min_margin", 0.5))
        if reject_unknown and best_score < threshold:
            return {
                "command": "unknown",
                "recognized": False,
                "reason": "below_likelihood_threshold",
                "best_candidate": best_cmd,
                "score": float(best_score),
                "threshold": float(threshold),
                "margin": margin,
                "scores": scores,
            }
        if reject_unknown and len(self.models) > 1 and margin < min_margin:
            return {
                "command": "unknown",
                "recognized": False,
                "reason": "low_likelihood_ratio_margin",
                "best_candidate": best_cmd,
                "score": float(best_score),
                "threshold": float(threshold),
                "margin": margin,
                "scores": scores,
            }

        return {
            "command": best_cmd,
            "recognized": True,
            "reason": "ok",
            "score": float(best_score),
            "threshold": float(threshold),
            "margin": margin,
            "scores": scores,
        }

    def recognize_wav(self, wav_path, reject_unknown=True):
        signal, sr = load_wav(wav_path, target_sr=self.sample_rate)
        return self.recognize_audio(signal, sample_rate=sr, reject_unknown=reject_unknown)

    def save(self, path, overwrite=False):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if overwrite else "xb"
        payload = {
            "format": "warehouse_voice_gmm_hmm",
            "version": self.FORMAT_VERSION,
            "recognizer": self,
        }
        with dest.open(mode) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError) as exc:
            raise ValueError(f"Could not load GMM-HMM voice model from {path}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "warehouse_voice_gmm_hmm":
            raise ValueError(f"Invalid GMM-HMM voice model file: {path}")
        return payload["recognizer"]
