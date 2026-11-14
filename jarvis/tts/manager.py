"""
Central Text-to-Speech manager.
Coordinates engine selection, privacy policy enforcement, graceful fallback to SAPI5,
and non-blocking audio playback.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from config import settings
from jarvis.audio.player import AudioPlayer
from jarvis.tts.base import BaseTTS, PrivacyViolationError, TTSError
from jarvis.tts.edge_tts_engine import EdgeTTSEngine
from jarvis.tts.pyttsx3_engine import Pyttsx3Engine
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tts.manager")


class TTSManager:
    """
    Coordinates speech synthesis engines and audio output.
    Ensures strict privacy boundaries and seamless offline fallback.
    """

    def __init__(
        self,
        engine_type: str | None = None,
        player: AudioPlayer | None = None,
        allow_online: bool | None = None,
    ) -> None:
        self.player = player or AudioPlayer()

        # Privacy mode determination
        if allow_online is None:
            self._allow_online = not settings.is_offline()
        else:
            self._allow_online = allow_online

        # Engines
        self.pyttsx3_engine = Pyttsx3Engine()
        self.edge_engine = EdgeTTSEngine(allow_online=self._allow_online)

        # Active engine selection
        requested_engine = (engine_type or settings.tts_engine).lower()

        # Enforce privacy check: Never silently route to online engine in offline mode
        if requested_engine == "edge" and not self._allow_online:
            logger.info("Configured for offline mode. Enforcing Windows SAPI5 (pyttsx3) engine.")
            self._active_engine_name = "pyttsx3"
        else:
            self._active_engine_name = requested_engine

    @property
    def active_engine_name(self) -> str:
        return self._active_engine_name

    @property
    def is_speaking(self) -> bool:
        """Returns True if speech is actively playing through the audio output."""
        return self.player.is_playing

    def stop(self) -> None:
        """Immediately interrupts any ongoing speech playback (barge-in)."""
        self.player.stop()

    def get_active_engine(self) -> BaseTTS:
        """Returns the current active TTS engine instance."""
        if self._active_engine_name == "edge" and self._allow_online:
            return self.edge_engine
        return self.pyttsx3_engine

    def synthesize(self, text: str, output_path: Path | None = None) -> Path:
        """
        Synthesizes text using the active engine with graceful offline fallback.
        """
        engine = self.get_active_engine()

        try:
            return engine.synthesize(text, output_path=output_path)
        except PrivacyViolationError:
            logger.warning("Online TTS blocked by privacy policy. Falling back to SAPI5.")
            return self.pyttsx3_engine.synthesize(text, output_path=output_path)
        except (TTSError, Exception) as e:
            # If online engine fails, fall back to offline SAPI5
            if engine.name == "edge":
                logger.warning(f"Edge-TTS failed ({e}). Gracefully falling back to Windows SAPI5.")
                return self.pyttsx3_engine.synthesize(text, output_path=output_path)
            raise

    def speak(
        self,
        text: str,
        blocking: bool = False,
        on_finish: Callable[[], Any] | None = None,
        auto_cleanup: bool = True,
    ) -> bool:
        """
        Synthesizes text and plays the synthesized audio.

        Args:
            text: Text to speak aloud.
            blocking: If True, blocks until speech audio finishes playing.
            on_finish: Optional callback invoked after playback completes.
            auto_cleanup: If True, removes the generated audio file after playback.

        Returns:
            True if synthesis and playback initiated successfully.
        """
        clean_text = text.strip()
        if not clean_text:
            return False

        try:
            audio_path = self.synthesize(clean_text)
            return self.player.play(
                audio_path=audio_path,
                blocking=blocking,
                on_finish=on_finish,
                auto_cleanup=auto_cleanup,
            )
        except Exception as e:
            logger.error(f"Speech playback failed: {e}")
            return False
