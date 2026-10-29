"""
Speech-to-Text (STT) layer for JARVIS AI.
"""

from jarvis.stt.base import BaseSTT, ModelNotFoundError, STTError
from jarvis.stt.vosk_engine import VoskEngine
from jarvis.stt.whisper_engine import FasterWhisperEngine

__all__ = [
    "BaseSTT",
    "STTError",
    "ModelNotFoundError",
    "FasterWhisperEngine",
    "VoskEngine",
]
