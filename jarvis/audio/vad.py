"""
Voice Activity Detection (VAD) subsystem for JARVIS.
Lightweight, real-time RMS energy-based speech boundary detection and endpointing.
Distinguishes active human speech from ambient silence without external cloud dependencies.
"""

from dataclasses import dataclass
import math
import struct
from typing import Sequence

import numpy as np

from config import settings
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.audio.vad")


def compute_rms(pcm_bytes: bytes) -> float:
    """
    Computes the Root Mean Square (RMS) energy of 16-bit mono PCM audio data.

    Args:
        pcm_bytes: Raw 16-bit mono PCM bytes.

    Returns:
        RMS energy value (0.0 to 32768.0).
    """
    if not pcm_bytes:
        return 0.0

    count = len(pcm_bytes) // 2
    if count == 0:
        return 0.0

    # Unpack 16-bit signed integers
    try:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if len(samples) == 0:
            return 0.0
        # Compute mean square using float64 to avoid overflow
        mean_square = np.mean(samples.astype(np.float64) ** 2)
        return float(np.sqrt(mean_square))
    except Exception:
        # Fallback to pure struct unpacking if numpy encounters an issue
        format_str = f"<{count}h"
        samples_tuple = struct.unpack(format_str, pcm_bytes[: count * 2])
        sum_squares = sum(s * s for s in samples_tuple)
        return math.sqrt(sum_squares / count)


@dataclass(frozen=True)
class VADFrameResult:
    """Analysis result for a single audio chunk."""
    is_speech: bool
    is_endpoint: bool
    rms: float
    speech_duration_ms: float = 0.0
    silence_duration_ms: float = 0.0


class VoiceActivityDetector:
    """
    Energy/RMS-based voice activity detector with configurable silence endpointing.
    Tracks ongoing speech bursts and signals when the speaker has paused.
    """

    def __init__(
        self,
        speech_threshold_rms: float | None = None,
        silence_timeout_ms: int | None = None,
        min_speech_ms: int = 250,
    ) -> None:
        self.speech_threshold_rms = (
            speech_threshold_rms
            if speech_threshold_rms is not None
            else settings.vad_speech_threshold_rms
        )
        self.silence_timeout_ms = silence_timeout_ms or settings.vad_silence_timeout_ms
        self.min_speech_ms = min_speech_ms

        self._is_speech_active = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0

    @property
    def is_speech_active(self) -> bool:
        """Returns True if speech is currently detected and active."""
        return self._is_speech_active

    def reset(self) -> None:
        """Resets the internal tracking state between conversational turns."""
        self._is_speech_active = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0

    def process_frame(self, pcm_bytes: bytes, frame_duration_ms: float = 30.0) -> VADFrameResult:
        """
        Processes an audio frame and determines speech presence and endpoint status.

        Args:
            pcm_bytes: Raw 16-bit mono PCM bytes for this frame.
            frame_duration_ms: Duration of this frame in milliseconds (default 30ms).

        Returns:
            VADFrameResult with speech state, RMS energy, and endpoint signal.
        """
        rms = compute_rms(pcm_bytes)
        is_speech = rms >= self.speech_threshold_rms
        is_endpoint = False

        if is_speech:
            self._speech_duration_ms += frame_duration_ms
            self._silence_duration_ms = 0.0

            # If speech duration exceeds minimum threshold, mark speech as active
            if self._speech_duration_ms >= self.min_speech_ms:
                self._is_speech_active = True
        else:
            if self._is_speech_active:
                self._silence_duration_ms += frame_duration_ms

                # Check for endpointing: Speaker was talking, and has now been silent long enough
                if self._silence_duration_ms >= self.silence_timeout_ms:
                    is_endpoint = True
                    self._is_speech_active = False

        return VADFrameResult(
            is_speech=is_speech,
            is_endpoint=is_endpoint,
            rms=rms,
            speech_duration_ms=self._speech_duration_ms,
            silence_duration_ms=self._silence_duration_ms,
        )
