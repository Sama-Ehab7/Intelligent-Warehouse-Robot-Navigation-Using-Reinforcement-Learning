"""Voice command definitions, reproducible WAV dataset generation, and GMM-HMM training CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from voice.audio_preprocessing import (
    DEFAULT_SAMPLE_RATE,
    is_microphone_available,
    load_wav,
    record_microphone,
    save_wav,
)
from voice.gmm_hmm_recognizer import GMMHMMCommandRecognizer


# Canonical voice commands mapped to their spoken phrases.
PREDEFINED_COMMANDS = {
    "start": "start simulation",
    "pause": "pause simulation",
    "resume": "resume simulation",
    "reset": "reset episode",
    "up": "move up",
    "down": "move down",
    "left": "move left",
    "right": "move right",
    "recharge": "recharge battery",
    "status": "robot status",
    "battery": "battery level",
    "q_learning": "select q learning",
    "sarsa": "select sarsa",
    "expected_sarsa": "select expected sarsa",
    "ensemble": "select ensemble",
}


def _synthesize_formant_fallback(phrase: str, sample_rate: int = DEFAULT_SAMPLE_RATE, rate_scale: float = 1.0, seed: int = 0):
    """Deterministic multi-formant acoustic waveform fallback when OS TTS file export is unavailable."""
    rng = np.random.default_rng(seed)
    # Assign distinct, acoustically separable vowel/consonant formant trajectories per character
    vowel_formants = {
        "a": (730.0, 1090.0, 2440.0),
        "e": (530.0, 1840.0, 2480.0),
        "i": (270.0, 2290.0, 3010.0),
        "o": (570.0, 840.0, 2410.0),
        "u": (300.0, 870.0, 2240.0),
    }
    chars = [c for c in phrase.lower() if c.isalpha()]
    seg_dur = max(0.04, 0.065 / rate_scale)
    segments = []
    f0_base = 125.0 + float(rng.uniform(-12.0, 12.0))

    for idx, ch in enumerate(chars):
        n = int(round(seg_dur * sample_rate))
        t = np.arange(n, dtype=np.float64) / sample_rate
        if ch in vowel_formants:
            f1, f2, f3 = vowel_formants[ch]
        else:
            code = ord(ch) - ord("a")
            f1 = 300.0 + (code % 7) * 85.0
            f2 = 1000.0 + ((code * 3) % 11) * 140.0
            f3 = 2300.0 + ((code * 5) % 9) * 110.0

        f0 = f0_base * (1.0 + 0.05 * np.sin(2.0 * np.pi * 3.0 * t + idx))
        sig = (
            0.50 * np.sin(2.0 * np.pi * f1 * t)
            + 0.30 * np.sin(2.0 * np.pi * f2 * t)
            + 0.15 * np.sin(2.0 * np.pi * f3 * t)
            + 0.20 * np.sin(2.0 * np.pi * f0 * t)
        )
        env = np.hanning(n)
        segments.append(sig * env)

    waveform = np.concatenate(segments) if segments else np.zeros(sample_rate // 2)
    waveform += rng.normal(0.0, 0.012, size=waveform.shape)
    peak = np.max(np.abs(waveform))
    if peak > 1e-8:
        waveform = 0.85 * waveform / peak
    # Add short leading/trailing silence
    pad = np.zeros(int(0.08 * sample_rate), dtype=np.float64)
    return np.concatenate([pad, waveform, pad]).astype(np.float32)


def generate_command_dataset(
    output_dir="data/voice_commands",
    commands=None,
    samples_per_command=6,
    use_sapi_tts=True,
    sample_rate=DEFAULT_SAMPLE_RATE,
    seed=42,
):
    """Generate reproducible WAV training/testing samples for each predefined voice command.

    Attempts real spoken English WAV synthesis via Windows SAPI5 (`pyttsx3.save_to_file`)
    at varied speaking rates and noise levels; falls back cleanly to multi-formant synthesis
    if the OS TTS backend is unavailable.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cmd_map = dict(commands or PREDEFINED_COMMANDS)
    rng = np.random.default_rng(seed)

    sapi_engine = None
    if use_sapi_tts:
        try:
            import pyttsx3

            sapi_engine = pyttsx3.init()
        except Exception:
            sapi_engine = None

    rates = [150, 175, 200]
    created_files = {}

    for cmd_idx, (cmd_name, phrase) in enumerate(sorted(cmd_map.items())):
        cmd_dir = out_root / cmd_name
        cmd_dir.mkdir(parents=True, exist_ok=True)
        files = []

        # Create clean base templates (either SAPI5 spoken English or formant fallback)
        base_waveforms = []
        if sapi_engine is not None:
            for r_idx, rate in enumerate(rates):
                tmp_wav = cmd_dir / f"_base_{r_idx}.wav"
                try:
                    sapi_engine.setProperty("rate", rate)
                    sapi_engine.save_to_file(phrase, str(tmp_wav))
                    sapi_engine.runAndWait()
                    if tmp_wav.is_file() and tmp_wav.stat().st_size > 100:
                        sig, _ = load_wav(tmp_wav, target_sr=sample_rate)
                        if sig.size >= 800:
                            base_waveforms.append(sig)
                except Exception:
                    pass
                finally:
                    if tmp_wav.is_file():
                        tmp_wav.unlink()

        if not base_waveforms:
            for r_idx, scale in enumerate((0.90, 1.0, 1.12)):
                base_waveforms.append(
                    _synthesize_formant_fallback(
                        phrase, sample_rate=sample_rate, rate_scale=scale, seed=seed + cmd_idx * 10 + r_idx
                    )
                )

        # Save `samples_per_command` varied WAV recordings per command (augmented with mild noise/gain)
        for s_idx in range(samples_per_command):
            base = base_waveforms[s_idx % len(base_waveforms)].copy()
            gain = float(rng.uniform(0.75, 1.0))
            noise_std = float(rng.uniform(0.002, 0.010))
            noisy = np.clip(base * gain + rng.normal(0.0, noise_std, size=base.shape), -1.0, 1.0)
            wav_path = cmd_dir / f"{cmd_name}_{s_idx + 1:02d}.wav"
            save_wav(wav_path, noisy, sample_rate=sample_rate)
            files.append(wav_path)

        created_files[cmd_name] = files

    if sapi_engine is not None:
        try:
            sapi_engine.stop()
        except Exception:
            pass

    return {
        "backend": "pyttsx3_sapi5" if sapi_engine is not None else "formant_fallback",
        "commands": sorted(created_files.keys()),
        "total_files": sum(len(v) for v in created_files.values()),
        "files": created_files,
    }


def train_and_evaluate_voice_model(
    data_dir="data/voice_commands",
    model_path="models/voice_gmm_hmm.pkl",
    n_states=5,
    n_mixtures=2,
    n_iter=12,
    seed=42,
    overwrite=False,
):
    """Train GMM-HMM models on a 2/3 train, 1/3 held-out test split and save full trained model."""
    root = Path(data_dir)
    train_data = {}
    test_items = []
    full_data = {}

    for cmd_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        wavs = sorted(cmd_dir.glob("*.wav"))
        if not wavs:
            continue
        sigs = [load_wav(w, target_sr=DEFAULT_SAMPLE_RATE)[0] for w in wavs]
        full_data[cmd_dir.name] = sigs
        split = max(1, (len(sigs) * 2) // 3)
        train_data[cmd_dir.name] = sigs[:split]
        for sig in sigs[split:]:
            test_items.append((cmd_dir.name, sig))

    if not train_data:
        raise ValueError(f"No WAV files found in {root}")

    # Evaluate held-out accuracy first
    eval_rec = GMMHMMCommandRecognizer(
        n_states=n_states, n_mixtures=n_mixtures, n_iter=n_iter, seed=seed
    ).fit_from_audio(train_data)

    correct = 0
    for true_cmd, sig in test_items:
        pred = eval_rec.recognize_audio(sig, reject_unknown=True)
        if pred["command"] == true_cmd:
            correct += 1
    held_out_accuracy = correct / len(test_items) if test_items else 1.0

    # Fit final model on all samples and persist
    final_rec = GMMHMMCommandRecognizer(
        n_states=n_states, n_mixtures=n_mixtures, n_iter=n_iter, seed=seed
    ).fit_from_audio(full_data)
    if model_path:
        final_rec.save(model_path, overwrite=overwrite)

    return final_rec, {
        "num_commands": len(full_data),
        "held_out_samples": len(test_items),
        "held_out_correct": correct,
        "held_out_accuracy": held_out_accuracy,
    }


def record_speaker_dataset(
    output_dir="data/voice_commands",
    commands=None,
    samples_per_command=4,
    duration=2.0,
    sample_rate=DEFAULT_SAMPLE_RATE,
    replace_existing=False,
):
    """Interactively record WAV samples from the user's microphone for speaker enrollment."""
    if not is_microphone_available():
        raise RuntimeError("No microphone input device detected.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    selected = list(commands) if commands else sorted(PREDEFINED_COMMANDS.keys())

    print(
        f"\nSpeaker Enrollment: recording {samples_per_command} samples x {len(selected)} commands "
        f"({duration:.1f}s each)."
    )
    print("Speak clearly right after you press Enter.\n")

    recorded_total = 0
    for cmd_name in selected:
        phrase = PREDEFINED_COMMANDS.get(cmd_name, cmd_name)
        cmd_dir = out_root / cmd_name
        cmd_dir.mkdir(parents=True, exist_ok=True)
        if replace_existing:
            for old_wav in cmd_dir.glob("*.wav"):
                old_wav.unlink()

        for s_idx in range(1, samples_per_command + 1):
            input(f"  [{cmd_name}] Sample {s_idx}/{samples_per_command} — Press ENTER, then say '{phrase}'...")
            print("    Recording...", end="", flush=True)
            sig, sr = record_microphone(duration=duration, sample_rate=sample_rate)
            rms = float(np.sqrt(np.mean(sig ** 2))) if sig.size else 0.0
            wav_path = cmd_dir / f"{cmd_name}_mic_{s_idx:02d}.wav"
            save_wav(wav_path, sig, sample_rate=sr)
            recorded_total += 1
            print(f" saved {wav_path.name} (rms={rms:.4f})")

    return recorded_total


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate voice WAV dataset and train GMM-HMM model.")
    parser.add_argument("--data-dir", default="data/voice_commands")
    parser.add_argument("--model-path", default="models/voice_gmm_hmm.pkl")
    parser.add_argument("--generate-dataset", action="store_true")
    parser.add_argument("--record-mic", action="store_true", help="Record your own voice via microphone.")
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="With --record-mic, replace existing WAVs in recorded command folders so the model adapts strictly to your voice.",
    )
    parser.add_argument(
        "--commands",
        nargs="+",
        default=None,
        help="Optional subset of command keys to record (e.g. start pause reset down right battery status ensemble).",
    )
    parser.add_argument("--duration", type=float, default=2.0, help="Recording duration in seconds per sample.")
    parser.add_argument("--samples-per-command", type=int, default=6)
    parser.add_argument("--n-states", type=int, default=5)
    parser.add_argument("--n-mixtures", type=int, default=2)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.generate_dataset:
        gen_info = generate_command_dataset(
            output_dir=args.data_dir,
            samples_per_command=args.samples_per_command,
        )
        print(
            f"Generated {gen_info['total_files']} WAV files across "
            f"{len(gen_info['commands'])} commands using backend={gen_info['backend']}."
        )

    if args.record_mic:
        total = record_speaker_dataset(
            output_dir=args.data_dir,
            commands=args.commands,
            samples_per_command=args.samples_per_command,
            duration=args.duration,
            replace_existing=args.replace_existing,
        )
        print(f"\nRecorded {total} microphone samples into {args.data_dir}.")

    rec, report = train_and_evaluate_voice_model(
        data_dir=args.data_dir,
        model_path=args.model_path,
        n_states=args.n_states,
        n_mixtures=args.n_mixtures,
        n_iter=args.n_iter,
        overwrite=args.overwrite,
    )
    print(
        f"Trained GMM-HMM recognizer for {report['num_commands']} commands -> {args.model_path}\n"
        f"Held-out accuracy: {report['held_out_correct']}/{report['held_out_samples']} "
        f"({report['held_out_accuracy']:.1%})"
    )


if __name__ == "__main__":
    main()
