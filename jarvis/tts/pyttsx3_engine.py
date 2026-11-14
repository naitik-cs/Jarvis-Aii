"""
Windows SAPI5 offline Text-to-Speech engine using pyttsx3.
100% on-device speech synthesis with zero network egress.
"""

from pathlib import Path
import threading
import time
from typing import Any
import uuid

import pyttsx3

from config import settings
from jarvis.tts.base import BaseTTS, TTSError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tts.pyttsx3")


def _ensure_com_initialized() -> None:
    """Initializes COM for the current thread on Windows."""
    try:
        import pythoncom
        pythoncom.CoInitialize()
    except Exception:
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass


class Pyttsx3Engine(BaseTTS):
    """
    Offline speech synthesizer utilizing the native Windows SAPI5 subsystem.
    """

    def __init__(
        self,
        voice_id: str | None = None,
        rate: int | None = None,
        volume: float | None = None,
    ) -> None:
        self._voice_id = voice_id
        self._rate = rate if rate is not None else settings.tts_rate
        self._volume = volume if volume is not None else settings.tts_volume
        self._lock = threading.Lock()
        self._cache_dir = settings.audio_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "pyttsx3"

    @property
    def is_offline(self) -> bool:
        return True

    def is_available(self) -> bool:
        """Verifies SAPI5 initialization."""
        try:
            with self._lock:
                _ensure_com_initialized()
                engine = pyttsx3.init()
                return engine is not None
        except Exception as e:
            logger.warning(f"Pyttsx3/SAPI5 not available: {e}")
            return False

    def get_voices(self) -> list[dict[str, Any]]:
        """Enumerates installed Windows SAPI5 voices."""
        voices_list: list[dict[str, Any]] = []
        try:
            with self._lock:
                _ensure_com_initialized()
                engine = pyttsx3.init()
                voices = engine.getProperty("voices")
                for v in voices:
                    voices_list.append({
                        "id": getattr(v, "id", ""),
                        "name": getattr(v, "name", ""),
                        "languages": getattr(v, "languages", []),
                        "gender": getattr(v, "gender", ""),
                        "age": getattr(v, "age", None),
                    })
        except Exception as e:
            logger.error(f"Error querying SAPI5 voices: {e}")
        return voices_list

    def set_voice(self, voice_id: str) -> None:
        """Sets the active voice ID."""
        self._voice_id = voice_id

    def set_rate(self, rate: int) -> None:
        """Sets speaking rate (words per minute)."""
        self._rate = rate

    def set_volume(self, volume: float) -> None:
        """Sets volume (0.0 to 1.0)."""
        self._volume = max(0.0, min(1.0, volume))

    def synthesize(self, text: str, output_path: Path | None = None) -> Path:
        """
        Synthesizes text into a local WAV audio file.
        """
        clean_text = text.strip()
        if not clean_text:
            raise TTSError("Cannot synthesize empty text.")

        if output_path is None:
            filename = f"sapi5_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.wav"
            target_path = self._cache_dir / filename
        else:
            target_path = Path(output_path).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)

        logger.debug(f"Synthesizing {len(clean_text)} chars via SAPI5 to {target_path.name}")

        try:
            with self._lock:
                _ensure_com_initialized()
                # Initialize per synthesis to guarantee clean COM state in multi-threaded environments
                engine = pyttsx3.init()
                if self._voice_id:
                    engine.setProperty("voice", self._voice_id)
                if self._rate:
                    engine.setProperty("rate", self._rate)
                if self._volume is not None:
                    engine.setProperty("volume", self._volume)

                engine.save_to_file(clean_text, str(target_path))
                engine.runAndWait()

            if not target_path.is_file() or target_path.stat().st_size == 0:
                raise TTSError(f"SAPI5 failed to generate audio output at {target_path}")

            return target_path

        except Exception as e:
            if isinstance(e, TTSError):
                raise
            raise TTSError(f"Pyttsx3 SAPI5 synthesis failed: {e}") from e
