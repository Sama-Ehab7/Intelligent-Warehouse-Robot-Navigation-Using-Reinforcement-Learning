"""Two-way Voice Interaction System using MFCC + GMM-HMM + TTS (Bonus Challenge 1)."""

from voice.audio_preprocessing import (
    AudioInputError,
    DEFAULT_SAMPLE_RATE,
    is_microphone_available,
    load_wav,
    preprocess_audio,
    record_microphone,
    save_wav,
)
from voice.command_manager import (
    PREDEFINED_COMMANDS,
    generate_command_dataset,
    train_and_evaluate_voice_model,
)
from voice.gmm_hmm_recognizer import (
    GMMHMMCommandRecognizer,
    GaussianMixtureEmission,
    LeftToRightGMMHMM,
)
from voice.mfcc_extractor import MFCCExtractor
from voice.speech_feedback import SpeechFeedbackManager
from voice.voice_command_handler import VoiceCommandHandler

__all__ = [
    "AudioInputError",
    "DEFAULT_SAMPLE_RATE",
    "is_microphone_available",
    "load_wav",
    "save_wav",
    "record_microphone",
    "preprocess_audio",
    "MFCCExtractor",
    "GaussianMixtureEmission",
    "LeftToRightGMMHMM",
    "GMMHMMCommandRecognizer",
    "PREDEFINED_COMMANDS",
    "generate_command_dataset",
    "train_and_evaluate_voice_model",
    "SpeechFeedbackManager",
    "VoiceCommandHandler",
]
