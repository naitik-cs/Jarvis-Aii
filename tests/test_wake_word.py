"""
Unit test suite for JARVIS Wake Word Detection subsystem.
Validates listener integration, confidence thresholding, refractory lockout,
activation chime synthesis, and model download safeguards.
"""

from pathlib import Path
import sys
import time

from config import settings
from jarvis.audio.capture import AudioCapture
from jarvis.wake_word.base import BaseWakeWord, WakeWordModelNotFoundError, WakeWordResult
from jarvis.wake_word.chime import generate_chime_wav
from jarvis.wake_word.detector import MockWakeWordDetector, OpenWakeWordDetector
from jarvis.utils.logger import setup_logging


def test_base_interface_conformance() -> bool:
    """Verifies that wake-word detectors inherit from BaseWakeWord."""
    print("-> [Unit Test] Verifying BaseWakeWord interface conformance...")
    detector = MockWakeWordDetector()
    real_detector = OpenWakeWordDetector(auto_download=False)

    assert isinstance(detector, BaseWakeWord)
    assert isinstance(real_detector, BaseWakeWord)
    assert detector.wake_phrase == "hey jarvis"
    assert real_detector.name == "openWakeWord"
    print("   [PASS] Interface contract validated.")
    return True


def test_confidence_threshold_gating() -> bool:
    """Verifies that confidence scores below threshold do not trigger activation."""
    print("-> [Unit Test] Verifying confidence threshold gating...")
    detector = MockWakeWordDetector(confidence_threshold=0.70)
    dummy_frame = b"\x00" * 960

    # 1. Below threshold (0.65)
    detector.set_simulated_score(0.65)
    res = detector.process_frame(dummy_frame)
    assert not res.detected, f"Expected detected=False for score 0.65, got {res.detected}"

    # 2. At threshold (0.70)
    detector.set_simulated_score(0.70)
    res = detector.process_frame(dummy_frame)
    assert res.detected, f"Expected detected=True for score 0.70, got {res.detected}"

    print("   [PASS] Confidence threshold gating verified (0.65 ignored, 0.70 triggered).")
    return True


def test_refractory_lockout_period() -> bool:
    """Verifies that refractory period suppresses immediate re-triggers."""
    print("-> [Unit Test] Verifying refractory lockout period...")
    detector = MockWakeWordDetector(confidence_threshold=0.70, refractory_period_seconds=0.3)
    dummy_frame = b"\x00" * 960

    # 1. First trigger
    detector.set_simulated_score(0.90)
    res1 = detector.process_frame(dummy_frame)
    assert res1.detected is True, "First frame with high confidence must trigger"

    # 2. Immediate second frame (within 0.3s lockout)
    res2 = detector.process_frame(dummy_frame)
    assert res2.detected is False, "Frame within refractory lockout must be suppressed"

    # 3. Wait for refractory period to expire
    time.sleep(0.35)
    res3 = detector.process_frame(dummy_frame)
    assert res3.detected is True, "Frame after refractory period must trigger"

    print("   [PASS] Refractory period verified: double-triggering prevented.")
    return True


def test_audio_capture_listener_coordination() -> bool:
    """Verifies that AudioCapture listener receives frames without opening a second audio stream."""
    print("-> [Unit Test] Verifying AudioCapture listener subscriber pattern...")
    capture = AudioCapture(sample_rate=16000, chunk_ms=30)
    received_frames: list[bytes] = []

    def frame_listener(frame: bytes) -> None:
        received_frames.append(frame)

    capture.add_listener(frame_listener)
    dummy_frame = b"\x02\x00" * capture.chunk_samples

    # 1. Normal frame delivery
    capture._audio_callback(dummy_frame, capture.chunk_samples, None, None)
    assert len(received_frames) == 1, "Listener should have received the frame"

    # 2. When capture is muted (Echo Barrier), listener must not receive frames
    capture.mute()
    capture._audio_callback(dummy_frame, capture.chunk_samples, None, None)
    assert len(received_frames) == 1, "Muted frames must not be delivered to listener"

    # 3. Unsubscribing listener
    capture.remove_listener(frame_listener)
    capture.unmute(cooldown_ms=0)
    capture._audio_callback(dummy_frame, capture.chunk_samples, None, None)
    assert len(received_frames) == 1, "Unsubscribed listener must not receive frames"

    print("   [PASS] Single-stream listener coordination and Echo Barrier integration verified.")
    return True


def test_activation_chime_generation() -> bool:
    """Verifies zero-download synthesized dual-tone chime generation."""
    print("-> [Unit Test] Verifying zero-download activation chime generation...")
    test_chime_path = settings.audio_cache_dir / "test_chime.wav"
    test_chime_path.unlink(missing_ok=True)

    try:
        path = generate_chime_wav(test_chime_path)
        assert path.is_file(), f"Chime file not found at {path}"
        file_size = path.stat().st_size
        assert file_size > 500, f"Chime file is unexpectedly small ({file_size} bytes)"
        print(f"   [PASS] Dual-tone activation chime generated ({file_size} bytes).")
        return True
    finally:
        test_chime_path.unlink(missing_ok=True)


def test_model_download_guard() -> bool:
    """Verifies that OpenWakeWordDetector strictly refuses to download models without approval."""
    print("-> [Unit Test] Verifying wake-word model download guard...")
    detector = OpenWakeWordDetector(auto_download=False)
    dummy_frame = b"\x00" * 960

    from unittest.mock import patch
    with patch.object(detector, "is_model_downloaded", return_value=False):
        try:
            detector.process_frame(dummy_frame)
            print("   [FAIL] OpenWakeWordDetector should have raised WakeWordModelNotFoundError when files are missing!")
            return False
        except WakeWordModelNotFoundError as e:
            assert "not yet downloaded" in str(e)
            print(f"   [PASS] Model download guard confirmed ({e}).")
            return True


def test_real_openwakeword_model_inference() -> bool:
    """Verifies real ONNX model loading and inference on a silent audio frame."""
    print("-> [Integration Test] Verifying real openWakeWord model inference...")
    detector = OpenWakeWordDetector()
    assert detector.is_available() is True, "openwakeword package must be available"
    assert detector.is_model_downloaded() is True, "Pretrained model files must be present"

    # Evaluate 80ms of silence (1280 samples * 2 bytes = 2560 bytes)
    silent_chunk = b"\x00" * 2560
    res = detector.process_frame(silent_chunk)

    assert isinstance(res, WakeWordResult)
    assert res.detected is False, "Silence should not trigger wake word"
    assert 0.0 <= res.confidence < 0.2, f"Expected low confidence on silence, got {res.confidence}"
    print(f"   [PASS] Real ONNX model inference verified (Silence confidence: {res.confidence:.4f}).")
    return True


def test_ghost_wake_prevention_after_detection() -> bool:
    """
    Verifies that feeding a detection, then silence in 480-sample frames,
    does not cause a second (ghost) wake-word detection.
    """
    print("-> [Unit Test] Verifying ghost wake-up prevention after detection...")
    refractory_sec = 0.1
    detector = OpenWakeWordDetector(
        confidence_threshold=0.70,
        refractory_period_seconds=refractory_sec,
    )
    assert detector.is_available() is True
    assert detector.is_model_downloaded() is True

    # 1. Trigger a detection using mocked high score output from predict
    detector._ensure_model_loaded()

    from unittest.mock import patch
    detection_frame = b"\x00" * 2560  # 1280 samples
    with patch.object(detector._model, "predict", return_value={"hey_jarvis_v0.1": 0.984}):
        det_result = detector.process_frame(detection_frame)

    assert det_result.detected is True, f"Expected detection=True, got {det_result.detected}"
    assert det_result.confidence == 0.984

    # Verify that model prediction buffer was cleared right after detection
    assert len(detector._model.prediction_buffer.get("hey_jarvis_v0.1", [])) == 0, (
        "Model prediction buffer must be cleared right after detection"
    )

    # Wait past refractory lockout window so subsequent frames are actually evaluated
    time.sleep(refractory_sec + 0.05)

    # 2. Feed silence in 480-sample frames (480 samples * 2 bytes = 960 bytes, matching AudioCapture chunk size)
    frame_480 = b"\x00" * 960
    for frame_idx in range(12):  # 12 frames * 30ms = 360ms of silence (multiple 1280-sample cycles)
        res = detector.process_frame(frame_480)
        assert res.detected is False, (
            f"Ghost wake-up detected on frame {frame_idx}! Confidence: {res.confidence}"
        )

    print("   [PASS] Ghost wake-up prevention verified: Detection followed by 480-sample silence caused no second detection.")
    return True


def run_live_wake_word_demo() -> None:
    """Live interactive microphone test listening for 'Hey Jarvis'."""
    from jarvis.audio.player import AudioPlayer
    from jarvis.wake_word.chime import play_activation_chime

    print("\n" + "=" * 60)
    print(" JARVIS Phase 4 - Live 'Hey Jarvis' Wake Word Detection Demo")
    print(" Say 'Hey Jarvis' into your microphone. Press Ctrl+C to stop.")
    print("=" * 60)

    detector = OpenWakeWordDetector()
    player = AudioPlayer()
    capture = AudioCapture()

    def on_frame(pcm_bytes: bytes) -> None:
        res = detector.process_frame(pcm_bytes)
        if res.detected:
            print(f"\n[WAKE WORD TRIGGERED!] 'Hey Jarvis' detected! (Confidence: {res.confidence:.3f})")
            play_activation_chime(player=player, blocking=False)
        else:
            sys.stdout.write(f"\rListening... [Score: {res.confidence:5.3f}]")
            sys.stdout.flush()

    capture.add_listener(on_frame)

    try:
        capture.start()
        print("Microphone active. Waiting for 'Hey Jarvis'...")
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopping wake word demo.")
    finally:
        capture.stop()


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 4 Verification: Wake Word Detection Layer")
    print("=" * 70)

    tests = [
        test_base_interface_conformance,
        test_confidence_threshold_gating,
        test_refractory_lockout_period,
        test_audio_capture_listener_coordination,
        test_activation_chime_generation,
        test_model_download_guard,
        test_real_openwakeword_model_inference,
        test_ghost_wake_prevention_after_detection,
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
        print(" RESULT: Phase 4 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 4 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test JARVIS Wake Word Detection.")
    parser.add_argument("--live", action="store_true", help="Launch live interactive microphone wake-word demo")
    args = parser.parse_args()

    if args.live:
        run_live_wake_word_demo()
        sys.exit(0)

    success = run_all_tests()
    sys.exit(0 if success else 1)
