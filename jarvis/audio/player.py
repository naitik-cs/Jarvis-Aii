"""
Non-blocking audio playback subsystem for JARVIS.
Provides thread-safe playback of WAV and MP3 files with instant cancellation (barge-in)
using Windows native Multimedia API (winmm.dll) and background thread coordination.
"""

from collections.abc import Callable
import ctypes
import os
from pathlib import Path
import threading
import time
from typing import Any

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.audio.player")

# Windows winmm.dll function pointer
try:
    _winmm = ctypes.windll.winmm
    _mciSendStringW = _winmm.mciSendStringW
    _mciSendStringW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    _mciSendStringW.restype = ctypes.c_uint
    _MCI_AVAILABLE = True
except Exception as e:
    logger.warning(f"Windows winmm.dll not available: {e}")
    _MCI_AVAILABLE = False


def _send_mci(command: str) -> str:
    """Executes a Windows MCI audio command and returns the response buffer."""
    if not _MCI_AVAILABLE:
        return ""
    buffer = ctypes.create_unicode_buffer(256)
    error_code = _mciSendStringW(command, buffer, 255, None)
    if error_code != 0:
        logger.debug(f"MCI command error {error_code} on: {command}")
    return buffer.value


class AudioPlayer:
    """
    Asynchronous, non-blocking audio player supporting WAV and MP3 playback.
    Supports instant cancellation for conversational barge-in.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_playing = False
        self._stop_event = threading.Event()
        self._playback_thread: threading.Thread | None = None
        self._current_alias = "jarvis_player"

    @property
    def is_playing(self) -> bool:
        """Returns True if audio is actively playing."""
        with self._lock:
            return self._is_playing

    def stop(self) -> None:
        """
        Immediately stops any ongoing audio playback.
        Thread-safe and idempotent for voice interruption.
        """
        with self._lock:
            if not self._is_playing:
                return
            logger.debug("Stopping active audio playback (Barge-in).")
            self._stop_event.set()
            _send_mci(f"stop {self._current_alias}")
            _send_mci(f"close {self._current_alias}")
            self._is_playing = False

        if self._playback_thread and self._playback_thread.is_alive():
            if threading.current_thread() != self._playback_thread:
                self._playback_thread.join(timeout=1.0)

    def play(
        self,
        audio_path: Path | str,
        blocking: bool = False,
        on_finish: Callable[[], Any] | None = None,
        auto_cleanup: bool = False,
    ) -> bool:
        """
        Plays an audio file (WAV or MP3).

        Args:
            audio_path: Path to the audio file.
            blocking: If True, blocks calling thread until playback finishes.
            on_finish: Optional callback to execute after playback finishes.
            auto_cleanup: If True, deletes the audio file after playback ends.

        Returns:
            True if playback started successfully, False otherwise.
        """
        path = Path(audio_path).resolve()
        if not path.is_file():
            logger.error(f"Cannot play audio: file not found at {path}")
            return False

        # Stop any active playback first
        self.stop()

        with self._lock:
            self._is_playing = True
            self._stop_event.clear()

        if blocking:
            self._play_worker(path, on_finish, auto_cleanup)
            return True
        else:
            self._playback_thread = threading.Thread(
                target=self._play_worker,
                args=(path, on_finish, auto_cleanup),
                daemon=True,
                name="JarvisAudioPlaybackThread",
            )
            self._playback_thread.start()
            return True

    def _play_worker(
        self,
        audio_path: Path,
        on_finish: Callable[[], Any] | None,
        auto_cleanup: bool,
    ) -> None:
        """Internal playback execution thread."""
        alias = self._current_alias
        try:
            # Normalize path for MCI (use forward slashes or short path)
            clean_path = str(audio_path).replace("\\", "/")

            # Close any leftover open handles on the alias
            _send_mci(f"close {alias}")

            ext = audio_path.suffix.lower()
            device_type = "waveaudio" if ext == ".wav" else "mpegvideo"

            # Open media
            open_cmd = f'open "{clean_path}" type {device_type} alias {alias}'
            res = _send_mci(open_cmd)

            # Start playback
            _send_mci(f"play {alias}")

            # Poll status until finished or stopped
            while not self._stop_event.is_set():
                status = _send_mci(f"status {alias} mode").strip().lower()
                if status != "playing":
                    # Playback has completed
                    break
                time.sleep(0.05)

        except Exception as e:
            logger.error(f"Error during audio playback: {e}")
        finally:
            # Clean up MCI session
            _send_mci(f"stop {alias}")
            _send_mci(f"close {alias}")

            with self._lock:
                self._is_playing = False

            # Execute completion callback
            if on_finish and not self._stop_event.is_set():
                try:
                    on_finish()
                except Exception as e:
                    logger.warning(f"Error in playback on_finish callback: {e}")

            # Optionally clean up temporary audio file
            if auto_cleanup:
                try:
                    if audio_path.is_file():
                        audio_path.unlink(missing_ok=True)
                        logger.debug(f"Cleaned up temporary audio: {audio_path}")
                except Exception as e:
                    logger.debug(f"Failed to delete temp audio file {audio_path}: {e}")
