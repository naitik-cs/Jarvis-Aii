"""
Microsoft Edge Neural Text-to-Speech engine using edge-tts.
Optional online service providing natural human voice cadence over HTTPS.
Strictly enforces privacy boundaries when offline mode is active.
"""

import asyncio
from pathlib import Path
import time
from typing import Any
import uuid

import edge_tts

from config import settings
from jarvis.tts.base import BaseTTS, PrivacyViolationError, TTSError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tts.edge")


class EdgeTTSEngine(BaseTTS):
    """
    Optional online neural speech synthesis using Microsoft Edge speech endpoints.
    Requires internet connectivity. Strictly blocked in offline mode.
    """

    def __init__(
        self,
        voice: str | None = None,
        rate: str | None = None,
        volume: str | None = None,
        allow_online: bool | None = None,
    ) -> None:
        self._voice = voice or settings.tts_voice_edge
        self._rate = rate or "+0%"  # edge-tts rate format: e.g. "+10%", "-5%"
        self._volume = volume or "+0%"
        # Privacy policy: If allow_online is None, inspect settings.is_offline()
        if allow_online is None:
            self._allow_online = not settings.is_offline()
        else:
            self._allow_online = allow_online

        self._cache_dir = settings.audio_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "edge"

    @property
    def is_offline(self) -> bool:
        return False

    def is_available(self) -> bool:
        """Checks if online execution is permitted and edge-tts is importable."""
        return self._allow_online

    def get_voices(self) -> list[dict[str, Any]]:
        """
        Retrieves list of Edge neural voices.
        Respects privacy mode; will not make network requests if offline mode is active.
        """
        if not self._allow_online:
            logger.debug("Edge-TTS voice listing blocked due to offline mode.")
            return []

        try:
            voices = asyncio.run(edge_tts.list_voices())
            return [
                {
                    "id": v.get("ShortName", ""),
                    "name": v.get("FriendlyName", ""),
                    "gender": v.get("Gender", ""),
                    "language": v.get("Locale", ""),
                }
                for v in voices
            ]
        except Exception as e:
            logger.warning(f"Could not fetch online Edge voices: {e}")
            return []

    def set_voice(self, voice_name: str) -> None:
        """Sets the active neural voice (e.g. 'en-US-ChristopherNeural')."""
        self._voice = voice_name

    def set_rate(self, rate_percentage: str) -> None:
        """Sets rate string, e.g. '+10%' or '-10%'."""
        self._rate = rate_percentage

    async def _synthesize_async(self, text: str, target_path: Path) -> None:
        """Internal asynchronous Edge TTS communication call."""
        communicate = edge_tts.Communicate(
            text=text,
            voice=self._voice,
            rate=self._rate,
            volume=self._volume,
        )
        await communicate.save(str(target_path))

    def synthesize(self, text: str, output_path: Path | None = None) -> Path:
        """
        Synthesizes text into an MP3 file via Edge Neural TTS over HTTPS.

        Raises:
            PrivacyViolationError: If called while offline mode is active.
            TTSError: If network or synthesis fails.
        """
        clean_text = text.strip()
        if not clean_text:
            raise TTSError("Cannot synthesize empty text.")

        # Hard privacy check: NEVER send text over network when offline mode is selected
        if not self._allow_online:
            msg = (
                "Privacy Violation: Edge-TTS requires external network egress and cannot be "
                "invoked when JARVIS is configured in offline mode."
            )
            logger.error(msg)
            raise PrivacyViolationError(msg)

        if output_path is None:
            filename = f"edge_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.mp3"
            target_path = self._cache_dir / filename
        else:
            target_path = Path(output_path).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)

        logger.debug(f"Synthesizing {len(clean_text)} chars via Edge-TTS ({self._voice}) to {target_path.name}")

        try:
            # Handle potential nested or running event loops
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # Running loop exists; schedule task in executor or run directly
                future = asyncio.run_coroutine_threadsafe(
                    self._synthesize_async(clean_text, target_path), loop
                )
                future.result(timeout=15.0)
            else:
                asyncio.run(self._synthesize_async(clean_text, target_path))

            if not target_path.is_file() or target_path.stat().st_size == 0:
                raise TTSError(f"Edge-TTS completed but output file is missing or empty at {target_path}")

            return target_path

        except PrivacyViolationError:
            raise
        except Exception as e:
            raise TTSError(f"Edge-TTS synthesis failed: {e}") from e
