"""
Abstract base class and exceptions for Speech-to-Text (STT) engines.
"""

from abc import ABC, abstractmethod
from typing import Any


class STTError(Exception):
    """Base exception for speech-to-text recognition failures."""
    pass


class ModelNotFoundError(STTError):
    """Raised when a speech recognition model is requested but not yet downloaded locally."""
    pass


class BaseSTT(ABC):
    """
    Abstract interface for all speech-to-text engines in JARVIS.
    Decouples audio transcription from microphone streaming and assistant logic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the identifier of the STT engine (e.g. 'faster-whisper', 'vosk')."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Returns the specific model tag/size (e.g. 'tiny.en', 'base.en')."""
        pass

    @property
    def is_offline(self) -> bool:
        """STT processing is strictly local with zero cloud telemetry."""
        return True

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the underlying engine dependencies are installed."""
        pass

    @abstractmethod
    def is_model_downloaded(self) -> bool:
        """Returns True if the required model weights exist locally in data/models/."""
        pass

    @abstractmethod
    def transcribe(self, audio_data: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribes raw 16-bit mono PCM audio data into plain text.

        Args:
            audio_data: Raw 16-bit mono PCM bytes.
            sample_rate: Audio sampling rate (default 16000 Hz).

        Returns:
            Transcribed text string.

        Raises:
            ModelNotFoundError: If local model weights are missing.
            STTError: If transcription fails.
        """
        pass
