"""
Abstract Base Class and exceptions for Text-to-Speech (TTS) engines.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class TTSError(Exception):
    """Base exception for TTS synthesis failures."""
    pass


class PrivacyViolationError(TTSError):
    """Raised when an online TTS engine is invoked while the assistant is in offline mode."""
    pass


class BaseTTS(ABC):
    """
    Abstract interface for all speech synthesis engines in JARVIS.
    Decouples voice generation from audio playback and orchestrator logic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the unique identifier of the TTS engine."""
        pass

    @property
    @abstractmethod
    def is_offline(self) -> bool:
        """Returns True if the engine operates 100% locally with zero network egress."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Checks if the engine dependencies and runtime resources are functional."""
        pass

    @abstractmethod
    def synthesize(self, text: str, output_path: Path | None = None) -> Path:
        """
        Synthesizes text into an audio file (WAV or MP3).

        Args:
            text: The plain text string to synthesize.
            output_path: Optional destination path. If None, a temporary cache path is generated.

        Returns:
            Path to the generated audio file.

        Raises:
            PrivacyViolationError: If an online engine is called in offline mode.
            TTSError: If speech synthesis fails.
        """
        pass

    @abstractmethod
    def get_voices(self) -> list[dict[str, Any]]:
        """
        Retrieves a list of available voice profiles for this engine.

        Returns:
            A list of dicts with 'id', 'name', 'gender', 'language' attributes.
        """
        pass
