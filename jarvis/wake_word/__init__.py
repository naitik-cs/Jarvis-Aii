"""
Wake Word Detection layer for JARVIS AI.
"""

from jarvis.wake_word.base import BaseWakeWord, WakeWordError, WakeWordModelNotFoundError, WakeWordResult
from jarvis.wake_word.chime import generate_chime_wav, play_activation_chime
from jarvis.wake_word.detector import MockWakeWordDetector, OpenWakeWordDetector

__all__ = [
    "BaseWakeWord",
    "WakeWordError",
    "WakeWordModelNotFoundError",
    "WakeWordResult",
    "OpenWakeWordDetector",
    "MockWakeWordDetector",
    "generate_chime_wav",
    "play_activation_chime",
]
