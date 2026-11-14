"""
Local wake-word detector using openWakeWord with strict download guards
and refractory false-activation suppression.
"""

from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from config import settings
from jarvis.wake_word.base import BaseWakeWord, WakeWordModelNotFoundError, WakeWordResult
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.wake_word.detector")

# Expected official model files
REQUIRED_WAKEWORD_FILES = [
    "hey_jarvis_v0.1.onnx",
    "melspectrogram.onnx",
    "embedding_model.onnx",
]


class OpenWakeWordDetector(BaseWakeWord):
    """
    Evaluates continuous audio frames for the phrase 'Hey Jarvis' using openWakeWord.
    Enforces a confidence threshold and refractory lockout against false activations.
    """

    def __init__(
        self,
        wake_phrase: str = "hey jarvis",
        confidence_threshold: float | None = None,
        refractory_period_seconds: float = 2.0,
        auto_download: bool = False,
    ) -> None:
        self._wake_phrase = wake_phrase
        self._confidence_threshold = (
            confidence_threshold if confidence_threshold is not None else settings.wake_word_threshold
        )
        self._refractory_period_seconds = refractory_period_seconds
        self._auto_download = auto_download

        self._model_dir = settings.models_dir / "wakeword"
        self._model_dir.mkdir(parents=True, exist_ok=True)

        self._model: Any = None
        self._lock = threading.Lock()
        self._last_trigger_time = 0.0
        self._audio_buffer = bytearray()

    @property
    def name(self) -> str:
        return "openWakeWord"

    @property
    def wake_phrase(self) -> str:
        return self._wake_phrase

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @property
    def refractory_period_seconds(self) -> float:
        return self._refractory_period_seconds

    def is_available(self) -> bool:
        """Verifies if openwakeword package is installed."""
        try:
            import openwakeword
            return True
        except ImportError:
            return False

    def is_model_downloaded(self) -> bool:
        """Checks if required ONNX model files exist in data/models/wakeword/ or openwakeword resources."""
        try:
            import openwakeword
            pkg_models = Path(openwakeword.__file__).parent / "resources" / "models"
            has_pkg = (pkg_models / "hey_jarvis_v0.1.onnx").is_file() or (pkg_models / "hey_jarvis.onnx").is_file()
        except ImportError:
            has_pkg = False

        has_local = (
            (self._model_dir / "hey_jarvis_v0.1.onnx").is_file()
            and (self._model_dir / "melspectrogram.onnx").is_file()
            and (self._model_dir / "embedding_model.onnx").is_file()
        )
        return has_pkg or has_local

    def clear_buffers(self) -> None:
        """Clears internal audio accumulator and wake-word model prediction/feature buffers."""
        with self._lock:
            self._audio_buffer.clear()
            if self._model is not None and hasattr(self._model, "reset"):
                self._model.reset()

    def reset(self) -> None:
        """Resets refractory timer and internal audio buffers."""
        with self._lock:
            self._last_trigger_time = 0.0
            self.clear_buffers()

    def download_model(self) -> None:
        """Explicitly downloads openWakeWord 'hey_jarvis' models."""
        import openwakeword.utils
        logger.info("Downloading openWakeWord 'hey_jarvis' models...")
        openwakeword.utils.download_models(["hey_jarvis"])

    def _ensure_model_loaded(self) -> None:
        """Loads ONNX models into memory; raises WakeWordModelNotFoundError if files are absent."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            if not self.is_model_downloaded() and not self._auto_download:
                missing = [f for f in REQUIRED_WAKEWORD_FILES if not (self._model_dir / f).is_file()]
                msg = (
                    f"openWakeWord models {missing} (~3.67 MB total) are not yet downloaded in {self._model_dir}. "
                    "Automatic download is blocked by policy. Please approve model download."
                )
                logger.warning(msg)
                raise WakeWordModelNotFoundError(msg)

            import openwakeword
            from openwakeword.model import Model

            local_model = self._model_dir / "hey_jarvis_v0.1.onnx"
            model_target = str(local_model) if local_model.is_file() else "hey_jarvis"

            self._model = Model(
                wakeword_models=[model_target],
                inference_framework="onnx",
            )
            logger.info("openWakeWord model 'hey_jarvis' loaded successfully.")

    def load_model(self) -> None:
        """Preloads the openWakeWord ONNX models into memory."""
        self._ensure_model_loaded()

    def process_frame(self, pcm_bytes: bytes) -> WakeWordResult:
        """
        Processes a raw 16-bit 16kHz mono audio chunk.
        Accumulates incoming frames into 1280-sample blocks before calling predict().

        Returns:
            WakeWordResult with detected flag and confidence score.
        """
        if not pcm_bytes:
            return WakeWordResult(detected=False, confidence=0.0, wake_phrase=self._wake_phrase)

        now = time.time()
        # Refractory period check: Block re-triggers within lockout window
        if now - self._last_trigger_time < self._refractory_period_seconds:
            with self._lock:
                self._audio_buffer.clear()
            return WakeWordResult(detected=False, confidence=0.0, wake_phrase=self._wake_phrase)

        self._ensure_model_loaded()

        chunk_bytes = 1280 * 2  # 1280 samples * 2 bytes/sample (16-bit mono) = 2560 bytes

        try:
            with self._lock:
                self._audio_buffer.extend(pcm_bytes)

                if len(self._audio_buffer) < chunk_bytes:
                    return WakeWordResult(
                        detected=False,
                        confidence=0.0,
                        wake_phrase=self._wake_phrase,
                    )

                detected = False
                last_score = 0.0

                while len(self._audio_buffer) >= chunk_bytes:
                    chunk = bytes(self._audio_buffer[:chunk_bytes])
                    del self._audio_buffer[:chunk_bytes]

                    audio_array = np.frombuffer(chunk, dtype=np.int16)
                    prediction = self._model.predict(audio_array)

                    # Get confidence score for hey_jarvis
                    score = 0.0
                    for model_key, val in prediction.items():
                        if "jarvis" in model_key.lower():
                            score = float(val)
                            break

                    last_score = score
                    if score >= self._confidence_threshold:
                        detected = True
                        self._last_trigger_time = now
                        logger.info(f"Wake word '{self._wake_phrase}' detected! (Confidence: {score:.3f})")
                        # Clear prediction and feature buffers immediately after detection; keep refractory timer running
                        if self._model is not None and hasattr(self._model, "reset"):
                            self._model.reset()
                        self._audio_buffer.clear()
                        break

                return WakeWordResult(
                    detected=detected,
                    confidence=last_score,
                    wake_phrase=self._wake_phrase,
                )

        except Exception as e:
            if isinstance(e, WakeWordModelNotFoundError):
                raise
            logger.error(f"Error during wake-word evaluation: {e}")
            return WakeWordResult(detected=False, confidence=0.0, wake_phrase=self._wake_phrase)


class MockWakeWordDetector(BaseWakeWord):
    """
    Mock wake-word detector for automated testing and zero-download verification.
    Can be triggered programmatically or via threshold test calls.
    """

    def __init__(
        self,
        wake_phrase: str = "hey jarvis",
        confidence_threshold: float = 0.70,
        refractory_period_seconds: float = 2.0,
    ) -> None:
        self._wake_phrase = wake_phrase
        self._confidence_threshold = confidence_threshold
        self._refractory_period_seconds = refractory_period_seconds
        self._last_trigger_time = 0.0
        self._simulated_score = 0.0

    @property
    def name(self) -> str:
        return "mock"

    @property
    def wake_phrase(self) -> str:
        return self._wake_phrase

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @property
    def refractory_period_seconds(self) -> float:
        return self._refractory_period_seconds

    def is_available(self) -> bool:
        return True

    def is_model_downloaded(self) -> bool:
        return True

    def clear_buffers(self) -> None:
        """Clears simulated score without resetting refractory timer."""
        self._simulated_score = 0.0

    def reset(self) -> None:
        self._last_trigger_time = 0.0
        self._simulated_score = 0.0

    def set_simulated_score(self, score: float) -> None:
        """Sets the simulated confidence score for the next frame."""
        self._simulated_score = score

    def process_frame(self, pcm_bytes: bytes) -> WakeWordResult:
        now = time.time()
        # Refractory period
        if now - self._last_trigger_time < self._refractory_period_seconds:
            return WakeWordResult(detected=False, confidence=0.0, wake_phrase=self._wake_phrase)

        score = self._simulated_score
        detected = score >= self._confidence_threshold
        if detected:
            self._last_trigger_time = now

        return WakeWordResult(
            detected=detected,
            confidence=score,
            wake_phrase=self._wake_phrase,
        )
