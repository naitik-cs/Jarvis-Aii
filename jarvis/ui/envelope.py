"""
Audio loudness envelope computation for speech playback visualization.
Extracts 50ms RMS loudness values from WAV (via wave) and MP3 (via PyAV) files,
scaled to [0.0, 1.0] for the Visual HUD speech_envelope animation.
"""

from pathlib import Path
import wave

import numpy as np

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.ui.envelope")


def compute_audio_envelope(file_path: str | Path, interval_ms: int = 50) -> list[float]:
    """
    Computes a loudness envelope (RMS per interval) from an audio file.
    Supports WAV files using the standard library wave module, and MP3 files
    using PyAV. Returns an empty list on any decode failure.
    """
    path = Path(file_path)
    if not path.is_file() or path.stat().st_size == 0:
        return []

    suffix = path.suffix.lower()
    try:
        if suffix == ".wav":
            return _compute_wav_envelope(path, interval_ms)
        elif suffix in (".mp3", ".ogg", ".aac"):
            return _compute_av_envelope(path, interval_ms)
        else:
            # Try wave first, then av
            try:
                return _compute_wav_envelope(path, interval_ms)
            except Exception:
                return _compute_av_envelope(path, interval_ms)
    except Exception as e:
        logger.debug(f"Failed to compute audio envelope for {path.name}: {e}")
        return []


def _compute_wav_envelope(path: Path, interval_ms: int) -> list[float]:
    """Extracts envelope from standard PCM WAV."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if not raw_frames:
        return []

    if sampwidth == 2:
        dtype = np.int16
        max_val = 32768.0
    elif sampwidth == 1:
        dtype = np.uint8
        max_val = 128.0
    else:
        dtype = np.int32
        max_val = 2147483648.0

    samples = np.frombuffer(raw_frames, dtype=dtype)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    samples = samples.astype(np.float32) / max_val
    step = int(framerate * (interval_ms / 1000.0))
    if step <= 0:
        return []

    envelope: list[float] = []
    for i in range(0, len(samples), step):
        chunk = samples[i:i + step]
        if len(chunk) == 0:
            continue
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        val = min(1.0, max(0.0, rms * 3.5))
        envelope.append(round(val, 3))

    return envelope


def _compute_av_envelope(path: Path, interval_ms: int) -> list[float]:
    """Extracts envelope from MP3 or other container formats via PyAV."""
    import av

    container = av.open(str(path))
    chunks: list[np.ndarray] = []
    sample_rate = 16000

    for frame in container.decode(audio=0):
        sample_rate = frame.sample_rate
        arr = frame.to_ndarray()
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        chunks.append(arr)

    container.close()

    if not chunks:
        return []

    samples = np.concatenate(chunks)
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768.0
    elif samples.dtype != np.float32:
        samples = samples.astype(np.float32)
        max_abs = np.max(np.abs(samples))
        if max_abs > 1.0:
            samples /= max_abs

    step = int(sample_rate * (interval_ms / 1000.0))
    if step <= 0:
        return []

    envelope: list[float] = []
    for i in range(0, len(samples), step):
        chunk = samples[i:i + step]
        if len(chunk) == 0:
            continue
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        val = min(1.0, max(0.0, rms * 3.5))
        envelope.append(round(val, 3))

    return envelope
