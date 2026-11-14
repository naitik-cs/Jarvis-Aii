"""
Abstract base class and exceptions for wake-word detection engines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class WakeWordError(Exception):
    """Base exception for wake-word engine errors."""
    pass


class WakeWordModelNotFoundError(WakeWordError):
    """Raised when wake-word model files are not yet downloaded locally."""
    pass


@dataclass(frozen=True)
class WakeWordResult:
    """Detection result for a stream frame."""
    detected: bool
    confidence: float
    wake_phrase: str


class BaseWakeWord(ABC):
    """
    Abstract interface for wake-word detection in JARVIS.
    Processes continuous audio chunks and signals activation upon keyword match.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Engine identifier (e.g. 'openWakeWord', 'mock')."""
        pass

    @property
    @abstractmethod
    def wake_phrase(self) -> str:
        """Target wake phrase (e.g. 'hey jarvis')."""
        pass

    @property
    @abstractmethod
    def confidence_threshold(self) -> float:
        """Confidence score required to trigger activation (0.0 to 1.0)."""
        pass

    @property
    @abstractmethod
    def refractory_period_seconds(self) -> float:
        """Lockout duration in seconds following an activation to prevent double-triggering."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the engine's library dependencies are installed."""
        pass

    @abstractmethod
    def is_model_downloaded(self) -> bool:
        """Returns True if required model weights exist locally on disk."""
        pass

    @abstractmethod
    def process_frame(self, pcm_bytes: bytes) -> WakeWordResult:
        """
        Processes a raw 16-bit mono PCM audio chunk.

        Args:
            pcm_bytes: Raw 16-bit 16kHz mono PCM bytes.

        Returns:
            WakeWordResult indicating whether activation occurred.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Resets detection buffers and refractory timers."""
        pass

    def clear_buffers(self) -> None:
        """Clears audio and prediction buffers without resetting the refractory timer."""
        self.reset()

