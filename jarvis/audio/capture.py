"""
Audio capture subsystem for JARVIS.
Streams 16kHz 16-bit mono PCM microphone audio into a bounded RAM circular buffer.
Includes an Acoustic Echo Barrier with mute/unmute and post-playback cooldown.
"""

from collections import deque
import threading
import time
from typing import Any

import sounddevice as sd

from config import settings
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.audio.capture")


class AudioCaptureError(Exception):
    """Base exception for microphone capture failures."""
    pass


class AudioCapture:
    """
    Microphone input stream manager.
    Keeps a rolling, bounded circular buffer in memory (RAM only, zero disk writes).
    Enforces acoustic echo protection to prevent JARVIS from transcribing its own speech.
    """

    def __init__(
        self,
        sample_rate: int | None = None,
        channels: int | None = None,
        chunk_ms: int | None = None,
        max_buffer_seconds: float = 10.0,
        device_index: int | None = None,
    ) -> None:
        self.sample_rate = sample_rate or settings.audio_sample_rate
        self.channels = channels or settings.audio_channels
        self.chunk_ms = chunk_ms or settings.audio_chunk_ms
        self.device_index = device_index

        # Calculate chunk size in samples: e.g. 16000 * 0.03 = 480 samples
        self.chunk_samples = int(self.sample_rate * (self.chunk_ms / 1000.0))
        self.bytes_per_sample = 2  # 16-bit PCM = 2 bytes per sample
        self.chunk_bytes = self.chunk_samples * self.channels * self.bytes_per_sample

        # Bounded circular buffer in RAM: max_chunks = max_buffer_seconds / (chunk_ms / 1000)
        max_chunks = int(max_buffer_seconds / (self.chunk_ms / 1000.0))
        self._buffer: deque[bytes] = deque(maxlen=max_chunks)
        self._listeners: list[Any] = []
        self._lock = threading.Lock()

        # Acoustic Echo Barrier states
        self._is_muted = False
        self._cooldown_until = 0.0

        # Stream lifecycle
        self._stream: sd.InputStream | None = None
        self._is_running = False

    def add_listener(self, callback: Any) -> None:
        """Subscribes a listener to receive real-time unmuted audio frames."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Any) -> None:
        """Unsubscribes a listener."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._is_muted or (time.time() < self._cooldown_until)

    def mute(self) -> None:
        """
        Immediately mutes audio capture and purges the circular buffer.
        Called when JARVIS begins speaking to prevent self-transcription.
        """
        with self._lock:
            self._is_muted = True
            self._buffer.clear()
            logger.debug("AudioCapture muted and buffer purged (Echo Barrier active).")

    def unmute(self, cooldown_ms: int = 400) -> None:
        """
        Unmutes audio capture with a post-speech cooldown period.
        Incoming frames are dropped during the cooldown to allow room reverberations to decay.

        Args:
            cooldown_ms: Delay in milliseconds before microphone starts buffering again.
        """
        with self._lock:
            self._is_muted = False
            self._cooldown_until = time.time() + (cooldown_ms / 1000.0)
            self._buffer.clear()
            logger.debug(f"AudioCapture unmuted with {cooldown_ms}ms echo decay cooldown.")

    def _audio_callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Sounddevice streaming callback invoked on a real-time audio thread."""
        if status:
            logger.debug(f"Sounddevice input status flag: {status}")

        now = time.time()
        listeners_to_notify: list[Any] = []

        with self._lock:
            # Drop frames if muted or within the post-speech cooldown window
            if self._is_muted or now < self._cooldown_until:
                return

            raw_bytes = bytes(indata)
            self._buffer.append(raw_bytes)
            listeners_to_notify = list(self._listeners)

        # Notify subscribers outside the lock to prevent deadlocks
        for listener in listeners_to_notify:
            try:
                listener(raw_bytes)
            except Exception as e:
                logger.debug(f"Error in AudioCapture listener: {e}")

    def start(self) -> None:
        """
        Starts non-blocking microphone audio streaming.
        """
        if self._is_running:
            return

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.chunk_samples,
                device=self.device_index,
                callback=self._audio_callback,
            )
            self._stream.start()
            self._is_running = True
            logger.info(
                f"AudioCapture started on device {self.device_index or 'Default'} "
                f"({self.sample_rate}Hz, {self.channels}ch, chunk={self.chunk_ms}ms)"
            )
        except Exception as e:
            self._is_running = False
            msg = f"Failed to open microphone input stream: {e}"
            logger.error(msg)
            raise AudioCaptureError(msg) from e

    def stop(self) -> None:
        """Stops the audio stream and releases hardware handles."""
        if not self._is_running:
            return

        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
        except Exception as e:
            logger.warning(f"Error while closing audio stream: {e}")
        finally:
            self._is_running = False
            logger.info("AudioCapture stopped.")

    def read_frame(self) -> bytes | None:
        """Pops and returns the oldest audio frame from the buffer, or None if empty."""
        with self._lock:
            if self._buffer:
                return self._buffer.popleft()
            return None

    def get_buffered_pcm(self) -> bytes:
        """
        Returns all accumulated PCM audio frames concatenated together as raw bytes.
        Does not clear the buffer.
        """
        with self._lock:
            return b"".join(self._buffer)

    def clear_buffer(self) -> None:
        """Clears all accumulated audio chunks in the circular buffer."""
        with self._lock:
            self._buffer.clear()
