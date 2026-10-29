"""
Text-to-Speech (TTS) layer for JARVIS AI.
"""

from jarvis.tts.base import BaseTTS, PrivacyViolationError, TTSError
from jarvis.tts.edge_tts_engine import EdgeTTSEngine
from jarvis.tts.manager import TTSManager
from jarvis.tts.pyttsx3_engine import Pyttsx3Engine

__all__ = [
    "BaseTTS",
    "TTSError",
    "PrivacyViolationError",
    "Pyttsx3Engine",
    "EdgeTTSEngine",
    "TTSManager",
]
