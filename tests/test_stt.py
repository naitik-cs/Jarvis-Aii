"""
Unit and integration test suite for JARVIS Audio Capture, VAD, and Local STT.
Separates fast mocked unit tests from optional live microphone tests.
"""

import argparse
from pathlib import Path
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np

from config import settings
from jarvis.audio.capture import AudioCapture, AudioCaptureError
from jarvis.audio.vad import VADFrameResult, VoiceActivityDetector, compute_rms
from jarvis.stt.base import BaseSTT, ModelNotFoundError, STTError
from jarvis.stt.whisper_engine import FasterWhisperEngine
from jarvis.utils.logger import setup_logging


def test_audio_capture_circular_buffer_bounds() -> bool:
    """Verifies that AudioCapture keeps a strictly bounded buffer in RAM with zero disk writes."""
    print("-> [Unit Test] Verifying AudioCapture RAM circular buffer bounds...")
    capture = AudioCapture(sample_rate=16000, chunk_ms=30, max_buffer_seconds=1.0)
    # 1.0 second / 0.03s chunk = 33 chunks max
    assert capture._buffer.maxlen is not None and capture._buffer.maxlen == 33

    dummy_chunk = b"\x00" * capture.chunk_bytes

    # Simulate feeding 50 chunks (exceeding the 33 chunk capacity)
    for _ in range(50):
        capture._audio_callback(dummy_chunk, capture.chunk_samples, None, None)

    assert len(capture._buffer) == 33, f"Buffer exceeded capacity: {len(capture._buffer)}"
    print("   [PASS] Circular buffer successfully bounded to RAM without leaking memory.")
    return True


def test_acoustic_echo_barrier_mute_and_cooldown() -> bool:
    """Verifies that the echo barrier drops frames during mute and post-speech cooldown."""
    print("-> [Unit Test] Verifying Acoustic Echo Barrier and post-speech cooldown...")
    capture = AudioCapture(sample_rate=16000, chunk_ms=30)
    dummy_chunk = b"\x01\x00" * capture.chunk_samples

    # 1. Verify normal unmuted capture
    capture._audio_callback(dummy_chunk, capture.chunk_samples, None, None)
    assert len(capture._buffer) == 1

    # 2. Mute capture (simulating JARVIS starting to speak)
    capture.mute()
    assert capture.is_muted is True
    assert len(capture._buffer) == 0, "Muting must purge previous buffer"

    # Audio arrival while muted must be discarded
    capture._audio_callback(dummy_chunk, capture.chunk_samples, None, None)
    assert len(capture._buffer) == 0, "Frames must be dropped while muted"

    # 3. Unmute with 300ms cooldown (simulating JARVIS finishing speech)
    capture.unmute(cooldown_ms=300)
    assert capture.is_muted is True, "Must report muted during cooldown window"

    # Audio arrival during the 300ms cooldown must be dropped
    capture._audio_callback(dummy_chunk, capture.chunk_samples, None, None)
    assert len(capture._buffer) == 0, "Frames must be dropped during echo decay cooldown"

    # Wait for cooldown to expire
    time.sleep(0.35)
    assert capture.is_muted is False, "Must be unmuted after cooldown expires"

    # Audio arrival after cooldown should be accepted
    capture._audio_callback(dummy_chunk, capture.chunk_samples, None, None)
    assert len(capture._buffer) == 1, "Frames must be recorded after cooldown"

    print("   [PASS] Acoustic Echo Barrier: Mute, buffer purge, and 300ms cooldown verified.")
    return True


def test_vad_energy_calculation() -> bool:
    """Verifies RMS energy computation on silent vs active audio frames."""
    print("-> [Unit Test] Verifying VAD RMS energy calculation...")
    # 1. Pure silence
    silent_pcm = b"\x00" * 960  # 480 samples of 16-bit 0
    rms_silence = compute_rms(silent_pcm)
    assert rms_silence == 0.0, f"Expected 0.0 for pure silence, got {rms_silence}"

    # 2. Sine wave at amplitude 4000
    t = np.linspace(0, 0.03, 480, endpoint=False)
    sine_samples = (4000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    sine_pcm = sine_samples.tobytes()
    rms_sine = compute_rms(sine_pcm)

    # Theoretical RMS of sine with peak A is A / sqrt(2) ≈ 4000 / 1.414 ≈ 2828
    assert 2500 < rms_sine < 3100, f"Expected RMS around 2828, got {rms_sine}"

    # 3. VAD frame discrimination
    vad = VoiceActivityDetector(speech_threshold_rms=500.0)
    res_silence = vad.process_frame(silent_pcm)
    res_speech = vad.process_frame(sine_pcm)

    assert not res_silence.is_speech, "Silent frame should not be classified as speech"
    assert res_speech.is_speech, "Sine frame should be classified as speech"

    print(f"   [PASS] Energy discrimination verified (Silence RMS: {rms_silence:.1f}, Signal RMS: {rms_sine:.1f}).")
    return True


def test_vad_silence_endpointing() -> bool:
    """Verifies that silence following sustained speech triggers an endpoint event."""
    print("-> [Unit Test] Verifying VAD speech boundary detection and silence endpointing...")
    vad = VoiceActivityDetector(
        speech_threshold_rms=500.0,
        silence_timeout_ms=300,
        min_speech_ms=90,  # 3 frames of 30ms
    )

    t = np.linspace(0, 0.03, 480, endpoint=False)
    speech_pcm = (3000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16).tobytes()
    silent_pcm = b"\x00" * 960

    # 1. Feed 4 frames (120ms) of active speech
    for _ in range(4):
        res = vad.process_frame(speech_pcm, frame_duration_ms=30)
    assert vad.is_speech_active is True, "Speech should be active after 120ms"
    assert not res.is_endpoint, "Should not trigger endpoint while actively speaking"

    # 2. Feed silence for 270ms (not yet reaching 300ms timeout)
    for _ in range(9):
        res = vad.process_frame(silent_pcm, frame_duration_ms=30)
        assert not res.is_endpoint, "Endpoint should not trigger prematurely"

    # 3. Feed the 10th frame (reaching 300ms silence)
    res = vad.process_frame(silent_pcm, frame_duration_ms=30)
    assert res.is_endpoint is True, "Endpoint must trigger when silence_timeout_ms is reached"
    assert vad.is_speech_active is False, "Speech state must reset after endpoint"

    print("   [PASS] Silence endpointing triggered accurately after speaker pause.")
    return True


def test_stt_model_download_guard() -> bool:
    """Verifies that FasterWhisperEngine strictly refuses to download models without approval."""
    print("-> [Unit Test] Verifying model download guard...")
    engine = FasterWhisperEngine(model_size="tiny.en", auto_download=False)

    dummy_pcm = b"\x00" * 16000 * 2  # 1 second of audio

    # With model not yet downloaded and auto_download=False, must raise ModelNotFoundError
    with patch.object(engine, "is_model_downloaded", return_value=False):
        try:
            engine.transcribe(dummy_pcm)
            print("   [FAIL] FasterWhisperEngine did not raise ModelNotFoundError when model is missing!")
            return False
        except ModelNotFoundError as e:
            assert "not yet downloaded" in str(e)
            print(f"   [PASS] Guard confirmed: Blocked unapproved download ({e}).")
            return True


def test_stt_transcription_with_mocked_model() -> bool:
    """Verifies transcription data flow using a mocked WhisperModel (no downloads)."""
    print("-> [Unit Test] Verifying STT transcription data flow with mocked model...")
    engine = FasterWhisperEngine(model_size="tiny.en")

    mock_segment = MagicMock()
    mock_segment.text = "Hello JARVIS, system diagnostic."

    mock_whisper_instance = MagicMock()
    mock_whisper_instance.transcribe.return_value = ([mock_segment], MagicMock())

    dummy_pcm = b"\x00" * 32000  # 1 second of 16kHz 16-bit PCM

    with patch.object(engine, "is_model_downloaded", return_value=True), \
         patch("faster_whisper.WhisperModel", return_value=mock_whisper_instance):

        transcript = engine.transcribe(dummy_pcm)
        assert transcript == "Hello JARVIS, system diagnostic.", f"Unexpected transcript: {transcript}"
        assert mock_whisper_instance.transcribe.called, "model.transcribe should have been called"

    print("   [PASS] Mocked STT transcription output verified.")
    return True


def test_microphone_device_error_handling() -> bool:
    """Verifies graceful handling when an invalid audio device index is specified."""
    print("-> [Unit Test] Verifying invalid device error handling...")
    capture = AudioCapture(device_index=99999)  # Non-existent device
    try:
        capture.start()
        print("   [FAIL] AudioCapture should have raised AudioCaptureError on invalid device!")
        capture.stop()
        return False
    except AudioCaptureError:
        print("   [PASS] AudioCapture raised AudioCaptureError gracefully on invalid device.")
        return True


def test_audio_capture_uses_raw_input_stream() -> bool:
    """Verifies that AudioCapture uses sd.RawInputStream and listeners receive chunk_bytes frames."""
    print("-> [Unit Test] Verifying AudioCapture uses RawInputStream and emits chunk_bytes...")
    capture = AudioCapture(sample_rate=16000, chunk_ms=30)
    received_frames: list[bytes] = []
    capture.add_listener(lambda f: received_frames.append(f))

    with patch("sounddevice.RawInputStream") as mock_raw_stream:
        mock_instance = MagicMock()
        mock_raw_stream.return_value = mock_instance

        capture.start()
        assert mock_raw_stream.called, "AudioCapture must instantiate sounddevice.RawInputStream"

        callback = mock_raw_stream.call_args[1]["callback"]
        raw_buffer = b"\x07\x00" * capture.chunk_samples
        callback(raw_buffer, capture.chunk_samples, None, None)

        assert len(received_frames) == 1
        assert len(received_frames[0]) == capture.chunk_bytes
        assert received_frames[0] == raw_buffer

        capture.stop()
        assert mock_instance.close.called

    print("   [PASS] AudioCapture confirmed using RawInputStream with exact chunk_bytes frame delivery.")
    return True


def run_live_microphone_demo() -> None:
    """Interactive live test: records from microphone and monitors RMS and VAD in real-time."""
    print("\n" + "=" * 60)
    print(" JARVIS Phase 3 - Live Microphone and VAD Monitoring Demo")
    print(" Speak into your microphone. Press Ctrl+C to stop.")
    print("=" * 60)

    capture = AudioCapture()
    vad = VoiceActivityDetector(speech_threshold_rms=400.0, silence_timeout_ms=800)

    try:
        capture.start()
        print("Microphone listening... (Watching audio energy and speech)")
        while True:
            frame = capture.read_frame()
            if frame:
                result = vad.process_frame(frame)
                state_str = "SPEAKING" if result.is_speech else "SILENCE "
                bar = "#" * min(50, int(result.rms / 100))
                sys.stdout.write(f"\r[{state_str}] RMS: {result.rms:6.1f} | {bar:<50}")
                sys.stdout.flush()

                if result.is_endpoint:
                    print("\n[ENDPOINT DETECTED] User finished speaking phrase!")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nStopping live microphone demo.")
    finally:
        capture.stop()


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 3 Verification: Audio Capture, VAD & STT")
    print("=" * 70)

    tests = [
        test_audio_capture_circular_buffer_bounds,
        test_acoustic_echo_barrier_mute_and_cooldown,
        test_vad_energy_calculation,
        test_vad_silence_endpointing,
        test_stt_model_download_guard,
        test_stt_transcription_with_mocked_model,
        test_microphone_device_error_handling,
        test_audio_capture_uses_raw_input_stream,
    ]

    all_passed = True
    for test_fn in tests:
        try:
            passed = test_fn()
            all_passed = all_passed and passed
        except Exception as e:
            print(f"   [FAIL] Test {test_fn.__name__} raised exception: {e}")
            all_passed = False

    print("=" * 70)
    if all_passed:
        print(" RESULT: Phase 3 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 3 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test JARVIS Audio Capture, VAD, and STT.")
    parser.add_argument("--live", action="store_true", help="Launch live interactive microphone VAD monitor")
    args = parser.parse_args()

    if args.live:
        run_live_microphone_demo()
        sys.exit(0)

    success = run_all_tests()
    sys.exit(0 if success else 1)
