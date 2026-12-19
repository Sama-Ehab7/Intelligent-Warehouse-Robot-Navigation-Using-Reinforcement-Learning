# Bonus 1 — Voice-Enabled Intelligent System (MFCC + GMM-HMM + TTS)

## Architecture
1. **Audio Input & Preprocessing (`voice/audio_preprocessing.py`):**
   - Supports 16 kHz mono WAV loading/saving (`load_wav`, `save_wav`) and live microphone recording (`record_microphone` via `sounddevice`, with `AudioInputError` fallback when no mic is attached).
   - Preprocessing pipeline: DC offset removal → peak normalization → energy-based Voice Activity Detection (`trim_silence`) → pre-emphasis filter $y[n] = x[n] - 0.97 x[n-1]$.
2. **MFCC Feature Extraction (`voice/mfcc_extractor.py`):**
   - 25 ms framing (10 ms hop) with Hamming window → 512-point FFT power spectrum → 26 triangular Mel-scale filters ($80\text{ Hz} - 8000\text{ Hz}$) → log filterbank energies → orthonormal Type-II DCT (`13` MFCCs) → Cepstral Mean Normalization (CMN) → `13` first-order $\Delta$ features (`26`-dim frames).
3. **GMM-HMM Recognizer (`voice/gmm_hmm_recognizer.py`):**
   - `LeftToRightGMMHMM`: $N=5$-state left-to-right Bakis HMM where each state emits frames from a $M=2$-component diagonal-covariance `GaussianMixtureEmission`.
   - Trained via log-space **Baum-Welch EM** (Forward-Backward $\alpha, \beta, \gamma, \xi$); scored via length-normalized Forward log-likelihood and decoded via Viterbi.
   - **Unknown / Noise Rejection:** Rejects silence (`RMS < 0.005`), utterances below class likelihood threshold ($\mu - 3\sigma$), and ambiguous inputs failing the Log-Likelihood Ratio margin test ($\text{LLR} < 0.5$).
4. **Command Dispatch & Spoken Feedback (`voice/voice_command_handler.py`, `voice/speech_feedback.py`):**
   - Maps 15 predefined commands (`start`, `pause`, `resume`, `reset`, `up`, `down`, `left`, `right`, `recharge`, `status`, `battery`, `q_learning`, `sarsa`, `expected_sarsa`, `ensemble`) to live simulation/GUI callbacks.
   - Non-blocking `pyttsx3` TTS worker thread announces decisions, movements, position, battery, charging, obstacle/blockage/robot collisions, random events, and episode success/failure.

## Training & Testing
```powershell
python -m voice.command_manager --generate-dataset --samples-per-command 6 --overwrite
python -m pytest tests/voice/ -v
```
To calibrate on your own microphone voice, save 16 kHz mono WAV recordings in `data/voice_commands/<command>/` and re-run `python -m voice.command_manager --overwrite`.
