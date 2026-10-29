"""
Activation chime generator and player for JARVIS.
Synthesizes a pleasant, zero-download dual-tone acknowledgment chime in RAM
using Python's standard library (wave and math).
"""

import math
from pathlib import Path
import struct
import wave

from config import settings
from jarvis.audio.player import AudioPlayer
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.wake_word.chime")

_CHIME_FILE_PATH = settings.audio_cache_dir / "jarvis_wake_chime.wav"


def generate_chime_wav(output_path: Path | None = None) -> Path:
    """
    Synthesizes a gentle two-tone chime (587 Hz D5 -> 880 Hz A5) into a WAV file.
    Uses pure standard library math with an exponential decay envelope.
    """
    target = output_path or _CHIME_FILE_PATH
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)

    sample_rate = 16000
    # Tone 1: D5 (587.33 Hz) for 80ms
    # Tone 2: A5 (880.00 Hz) for 140ms
    tones = [
        (587.33, 0.08, 0.25),
        (880.00, 0.14, 0.35),
    ]

    samples: list[int] = []

    for freq, duration, amplitude in tones:
        total_samples = int(sample_rate * duration)
        for i in range(total_samples):
            t = i / sample_rate
            # Smooth attack and exponential decay envelope
            envelope = math.exp(-3.5 * (i / total_samples))
            val = math.sin(2.0 * math.pi * freq * t) * envelope * amplitude
            sample_int = int(val * 32767.0)
            samples.append(max(-32768, min(32767, sample_int)))

    # Write WAV file
    with wave.open(str(target), "wb") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        raw_data = struct.pack(f"<{len(samples)}h", *samples)
        wav_file.writeframes(raw_data)

    logger.debug(f"Generated activation chime at {target}")
    return target


def play_activation_chime(player: AudioPlayer | None = None, blocking: bool = False) -> None:
    """Plays the JARVIS wake acknowledgment chime asynchronously or blocking."""
    try:
        chime_path = generate_chime_wav()
        audio_player = player or AudioPlayer()
        audio_player.play(chime_path, blocking=blocking, auto_cleanup=False)
    except Exception as e:
        logger.warning(f"Could not play activation chime: {e}")
