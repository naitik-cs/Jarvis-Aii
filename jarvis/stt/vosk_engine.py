"""
Optional offline Speech-to-Text fallback engine using Vosk.
"""

from pathlib import Path
import threading
from typing import Any

from config import settings
from jarvis.stt.base import BaseSTT, ModelNotFoundError, STTError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.stt.vosk")


class VoskEngine(BaseSTT):
    """
    Offline speech-to-text fallback engine using Vosk (Kaldi-based).
    Extremely lightweight CPU recognition (~100 MB RAM).
    """

    def __init__(
        self,
        model_name: str = "vosk-model-small-en-us-0.15",
    ) -> None:
        self._model_name = model_name
        self._model_dir = settings.models_dir / "vosk" / model_name
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "vosk"

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        """Verifies if vosk is installed."""
        try:
            import vosk
            return True
        except ImportError:
            return False

    def is_model_downloaded(self) -> bool:
        """Checks if the Vosk model directory exists and has model files."""
        return self._model_dir.is_dir() and any(self._model_dir.iterdir())

    def transcribe(self, audio_data: bytes, sample_rate: int = 16000) -> str:
        """Transcribes PCM bytes using Vosk."""
        if not self.is_available():
            raise STTError("Vosk package is not installed in the current environment.")

        if not self.is_model_downloaded():
            raise ModelNotFoundError(
                f"Vosk model '{self._model_name}' (~40 MB) is not found at {self._model_dir}."
            )

        import json
        from vosk import KaldiRecognizer, Model

        with self._lock:
            if self._model is None:
                self._model = Model(str(self._model_dir))

            recognizer = KaldiRecognizer(self._model, sample_rate)
            recognizer.AcceptWaveform(audio_data)
            res = json.loads(recognizer.FinalResult())
            return res.get("text", "").strip()
