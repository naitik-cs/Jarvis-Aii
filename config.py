"""
JARVIS AI Assistant - Central Configuration Module
Zero-dependency, typed configuration loader utilizing Python's standard library.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional

# Base Project Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "jarvis.db"


def _load_env_file(env_path: Path) -> dict[str, str]:
    """
    Lightweight, zero-dependency .env file parser.
    Reads key=value pairs, stripping comments and surrounding whitespace/quotes.
    """
    env_vars: dict[str, str] = {}
    if not env_path.is_file():
        return env_vars

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "=" in stripped:
                key, val = stripped.split("=", 1)
                key = key.strip()
                val = val.strip()
                # Remove inline comment if present outside quotes
                if not (val.startswith(('"', "'")) and val.endswith(('"', "'"))):
                    val = val.split("#", 1)[0].strip()
                else:
                    val = val[1:-1]
                env_vars[key] = val
    return env_vars


# Load from .env if present into os.environ (without overwriting existing system env)
_ENV_FILE_VARS = _load_env_file(BASE_DIR / ".env")
for _k, _v in _ENV_FILE_VARS.items():
    if _k not in os.environ:
        os.environ[_k] = _v


def _get_env_str(key: str, default: str) -> str:
    return os.getenv(key, default).strip()


def _get_env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def _get_env_int(key: str, default: int) -> int:
    val = os.getenv(key, "").strip()
    try:
        return int(val)
    except ValueError:
        return default


def _get_env_float(key: str, default: float) -> float:
    val = os.getenv(key, "").strip()
    try:
        return float(val)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings container."""

    # Operational Profile
    mode: str = field(default_factory=lambda: _get_env_str("JARVIS_MODE", "offline").lower())

    # Ollama Service
    ollama_base_url: str = field(default_factory=lambda: _get_env_str("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _get_env_str("OLLAMA_MODEL", "llama3.2:latest"))
    ollama_timeout_seconds: int = field(default_factory=lambda: _get_env_int("OLLAMA_TIMEOUT_SECONDS", 60))

    # Text-to-Speech (TTS)
    tts_engine: str = field(default_factory=lambda: _get_env_str("TTS_ENGINE", "pyttsx3").lower())
    tts_voice_edge: str = field(default_factory=lambda: _get_env_str("TTS_VOICE_EDGE", "en-US-ChristopherNeural"))
    tts_rate: int = field(default_factory=lambda: _get_env_int("TTS_RATE", 200))
    tts_volume: float = field(default_factory=lambda: _get_env_float("TTS_VOLUME", 1.0))

    # Speech-to-Text (STT)
    stt_engine: str = field(default_factory=lambda: _get_env_str("STT_ENGINE", "faster-whisper").lower())
    stt_model_size: str = field(default_factory=lambda: _get_env_str("STT_MODEL_SIZE", "base.en"))
    stt_device: str = field(default_factory=lambda: _get_env_str("STT_DEVICE", "cpu"))
    stt_compute_type: str = field(default_factory=lambda: _get_env_str("STT_COMPUTE_TYPE", "int8"))
    stt_beam_size: int = field(default_factory=lambda: _get_env_int("STT_BEAM_SIZE", 3))
    stt_hotwords: str = field(
        default_factory=lambda: _get_env_str(
            "STT_HOTWORDS",
            "Jarvis, time, date, battery level, CPU usage, memory, volume, percent, search the web, remember, notepad, calculator, calc, vscode, code, browser, edge, explorer, paint",
        )
    )

    # Wake Word
    wake_word: str = field(default_factory=lambda: _get_env_str("WAKE_WORD", "hey jarvis").lower())
    wake_word_threshold: float = field(default_factory=lambda: _get_env_float("WAKE_WORD_THRESHOLD", 0.70))

    # Audio & Voice Activity Detection
    audio_sample_rate: int = field(default_factory=lambda: _get_env_int("AUDIO_SAMPLE_RATE", 16000))
    audio_channels: int = field(default_factory=lambda: _get_env_int("AUDIO_CHANNELS", 1))
    audio_chunk_ms: int = field(default_factory=lambda: _get_env_int("AUDIO_CHUNK_MS", 30))
    vad_silence_timeout_ms: int = field(default_factory=lambda: _get_env_int("VAD_SILENCE_TIMEOUT_MS", 800))
    vad_speech_threshold_rms: float = field(
        default_factory=lambda: _get_env_float("VAD_SPEECH_THRESHOLD_RMS", 120.0)
    )

    # Tools & Safety
    enable_web_search: bool = field(default_factory=lambda: _get_env_bool("ENABLE_WEB_SEARCH", False))
    require_confirmation_for_actions: bool = field(
        default_factory=lambda: _get_env_bool("REQUIRE_CONFIRMATION_FOR_ACTIONS", True)
    )

    # Visual HUD Interface
    enable_hud: bool = field(default_factory=lambda: _get_env_bool("ENABLE_HUD", True))
    hud_port: int = field(default_factory=lambda: _get_env_int("HUD_PORT", 8765))
    hud_theme: str = field(default_factory=lambda: _get_env_str("HUD_THEME", "iris").lower())

    # Live Information & Location
    home_city: str = field(default_factory=lambda: _get_env_str("HOME_CITY", "Alwar"))
    news_feed_url: str = field(
        default_factory=lambda: _get_env_str(
            "NEWS_FEED_URL",
            "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
        )
    )
    news_topic_feed_url: str = field(
        default_factory=lambda: _get_env_str(
            "NEWS_TOPIC_FEED_URL",
            "https://news.google.com/rss/search?q={topic}&hl=en-IN&gl=IN&ceid=IN:en",
        )
    )

    # Logging
    log_level: str = field(default_factory=lambda: _get_env_str("LOG_LEVEL", "INFO").upper())
    log_file_path: Path = field(default_factory=lambda: LOGS_DIR / "jarvis.log")

    # Directory Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    logs_dir: Path = LOGS_DIR
    audio_cache_dir: Path = AUDIO_CACHE_DIR
    models_dir: Path = MODELS_DIR
    db_path: Path = DB_PATH

    def is_offline(self) -> bool:
        """Returns True if the assistant is running strictly in full offline mode."""
        return self.mode == "offline"


# Singleton instance
settings = Settings()
