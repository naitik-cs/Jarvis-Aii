"""
Local Speech-to-Text engine using faster-whisper (CTranslate2).
100% offline speech recognition optimized for CPU execution.
Guards against automatic model downloads without explicit user approval.
"""

from pathlib import Path
import threading
from typing import Any

import numpy as np

from config import settings
from jarvis.stt.base import BaseSTT, ModelNotFoundError, STTError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.stt.whisper")

# Approximate download sizes for information
MODEL_APPROX_SIZES = {
    "tiny.en": "~75 MB",
    "base.en": "~140 MB",
    "small.en": "~460 MB",
    "medium.en": "~1.5 GB",
}


class FasterWhisperEngine(BaseSTT):
    """
    Offline speech-to-text engine using CTranslate2 and Faster-Whisper.
    Operates strictly locally on CPU with INT8 quantization.
    """

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        auto_download: bool = False,
    ) -> None:
        self._model_size = model_size or settings.stt_model_size
        self._device = device or settings.stt_device
        self._compute_type = compute_type or settings.stt_compute_type
        self._auto_download = auto_download

        self._model_dir = settings.models_dir / "whisper"
        self._model_dir.mkdir(parents=True, exist_ok=True)

        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "faster-whisper"

    @property
    def model_name(self) -> str:
        return self._model_size

    def is_available(self) -> bool:
        """Verifies faster_whisper importability."""
        try:
            import faster_whisper
            return True
        except ImportError:
            return False

    def is_model_downloaded(self) -> bool:
        """Checks if model files already exist in local models storage."""
        if not self._model_dir.is_dir():
            return False

        # Look for model snapshot folders (e.g. models--Systran--faster-whisper-tiny.en or direct directory)
        for path in self._model_dir.rglob("model.bin"):
            if self._model_size in str(path):
                return True
        return False

    def download_model(self) -> None:
        """
        Explicitly triggers model download into local models directory.
        Must only be invoked after user approval.
        """
        approx_size = MODEL_APPROX_SIZES.get(self._model_size, "unknown size")
        logger.info(f"Downloading faster-whisper model '{self._model_size}' ({approx_size}) to {self._model_dir}...")

        from faster_whisper import WhisperModel
        with self._lock:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
                download_root=str(self._model_dir),
            )
        logger.info(f"Model '{self._model_size}' successfully loaded and cached.")

    def _ensure_model_loaded(self) -> None:
        """Loads model into memory if available; raises error if missing and auto_download is disabled."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            if not self.is_model_downloaded() and not self._auto_download:
                approx_size = MODEL_APPROX_SIZES.get(self._model_size, "unknown size")
                msg = (
                    f"Faster-Whisper model '{self._model_size}' ({approx_size}) is not yet downloaded locally. "
                    "Automatic download is blocked by policy. Please approve downloading this model."
                )
                logger.warning(msg)
                raise ModelNotFoundError(msg)

            from faster_whisper import WhisperModel
            local_only = self.is_model_downloaded() or settings.is_offline()
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
                download_root=str(self._model_dir),
                local_files_only=local_only,
            )

    def transcribe(self, audio_data: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribes 16-bit mono PCM bytes into text locally using Faster-Whisper.
        """
        if not audio_data:
            return ""

        self._ensure_model_loaded()

        try:
            # Convert 16-bit PCM bytes to normalized float32 array (-1.0 to 1.0)
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

            with self._lock:
                segments, info = self._model.transcribe(
                    audio_array,
                    language="en",
                    beam_size=1,
                    temperature=0.0,
                    vad_filter=False,  # Audio has already been endpointed by our local VAD
                )

                transcript_parts: list[str] = []
                for segment in segments:
                    text = segment.text.strip()
                    if text:
                        transcript_parts.append(text)

                result = " ".join(transcript_parts).strip()
                logger.debug(f"Transcribed audio ({len(audio_data)} bytes) -> \"{result}\"")
                return result

        except Exception as e:
            if isinstance(e, ModelNotFoundError):
                raise
            msg = f"Faster-Whisper transcription failed: {e}"
            logger.error(msg)
            raise STTError(msg) from e
