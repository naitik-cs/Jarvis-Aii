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
    speech_probability: float = 0.0


class VoiceActivityDetector:
    """
    Voice activity detector powered primarily by Silero VAD ONNX with
    automatic RMS energy fallback. Provides configurable silence endpointing
    and robust speech onset detection.
    """

    def __init__(
        self,
        speech_threshold_rms: float | None = None,
        silence_timeout_ms: int | None = None,
        min_speech_ms: int = 250,
        silero_threshold: float = 0.5,
        use_silero: bool = True,
    ) -> None:
        self.speech_threshold_rms = (
            speech_threshold_rms
            if speech_threshold_rms is not None
            else settings.vad_speech_threshold_rms
        )
        self.silence_timeout_ms = silence_timeout_ms or settings.vad_silence_timeout_ms
        self.min_speech_ms = min_speech_ms
        self.silero_threshold = silero_threshold
        self.use_silero = use_silero

        self._is_speech_active = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0

        # Silero VAD ONNX model session and recurrent state
        self._silero_session = None
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sample_rate_tensor = np.array(16000, dtype=np.int64)

        if self.use_silero:
            self._init_silero()

    def _init_silero(self) -> None:
        """Initializes Silero VAD ONNX session if available."""
        model_path = settings.models_dir / "wakeword" / "silero_vad.onnx"
        if not model_path.is_file():
            logger.debug(f"Silero VAD model not found at {model_path}. Using RMS detector fallback.")
            return

        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3  # Warning level only
            self._silero_session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            logger.info("Silero VAD ONNX model initialized successfully.")
        except Exception as e:
            logger.warning(f"Failed to initialize Silero VAD ({e}). Falling back to RMS.")
            self._silero_session = None

    @property
    def is_speech_active(self) -> bool:
        """Returns True if speech is currently detected and active."""
        return self._is_speech_active

    @property
    def using_silero(self) -> bool:
        """Returns True if Silero VAD ONNX is currently active."""
        return self._silero_session is not None

    def reset(self) -> None:
        """Resets the internal tracking state between conversational turns."""
        self._is_speech_active = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._h.fill(0.0)
        self._c.fill(0.0)

    def process_frame(self, pcm_bytes: bytes, frame_duration_ms: float = 30.0) -> VADFrameResult:
        """
        Processes an audio frame and determines speech presence and endpoint status.
        Uses Silero VAD neural network if loaded; falls back to RMS thresholding.

        Args:
            pcm_bytes: Raw 16-bit mono PCM bytes for this frame.
            frame_duration_ms: Duration of this frame in milliseconds (default 30ms).

        Returns:
            VADFrameResult with speech state, RMS energy, and endpoint signal.
        """
        rms = compute_rms(pcm_bytes)
        speech_prob = 0.0
        is_speech = False

        if self._silero_session is not None and len(pcm_bytes) > 0:
            try:
                # Convert 16-bit signed PCM to float32 normalized [-1.0, 1.0]
                audio_float = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                tensor_input = np.expand_dims(audio_float, axis=0)  # Shape [1, samples]

                out, self._h, self._c = self._silero_session.run(
                    None,
                    {
                        "input": tensor_input,
                        "sr": self._sample_rate_tensor,
                        "h": self._h,
                        "c": self._c,
                    },
                )
                speech_prob = float(out[0][0])
                is_speech = speech_prob >= self.silero_threshold
            except Exception as e:
                logger.debug(f"Silero VAD inference failed: {e}. Falling back to RMS.")
                is_speech = rms >= self.speech_threshold_rms
                speech_prob = 1.0 if is_speech else 0.0
        else:
            # Fallback to RMS thresholding
            is_speech = rms >= self.speech_threshold_rms
            speech_prob = 1.0 if is_speech else 0.0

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
            else:
                # FIX: Reset speech accumulation during silence before speech becomes active
                # This prevents isolated noise clicks from accumulating across silence into false speech onset
                self._speech_duration_ms = 0.0

        return VADFrameResult(
            is_speech=is_speech,
            is_endpoint=is_endpoint,
            rms=rms,
            speech_duration_ms=self._speech_duration_ms,
            silence_duration_ms=self._silence_duration_ms,
            speech_probability=speech_prob,
        )
