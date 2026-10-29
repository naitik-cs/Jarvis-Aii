"""
Audio hardware, capture, VAD, and playback subsystem.
"""

from jarvis.audio.capture import AudioCapture, AudioCaptureError
from jarvis.audio.player import AudioPlayer
from jarvis.audio.vad import VADFrameResult, VoiceActivityDetector, compute_rms

__all__ = [
    "AudioCapture",
    "AudioCaptureError",
    "AudioPlayer",
    "VoiceActivityDetector",
    "VADFrameResult",
    "compute_rms",
]
