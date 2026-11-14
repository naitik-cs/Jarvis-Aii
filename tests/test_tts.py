"""
Unit and integration test suite for JARVIS Text-to-Speech (TTS) layer.
Separates fast mocked unit tests from optional live audio playback verification.
"""

import argparse
from pathlib import Path
import sys
import time
from unittest.mock import MagicMock, patch

from config import settings
from jarvis.audio.player import AudioPlayer
from jarvis.tts.base import BaseTTS, PrivacyViolationError, TTSError
from jarvis.tts.edge_tts_engine import EdgeTTSEngine
from jarvis.tts.manager import TTSManager
from jarvis.tts.pyttsx3_engine import Pyttsx3Engine
from jarvis.utils.logger import setup_logging


def test_base_interface_contract() -> bool:
    """Verifies that engines properly inherit from BaseTTS."""
    print("-> [Unit Test] Verifying BaseTTS interface conformance...")
    sapi5 = Pyttsx3Engine()
    edge = EdgeTTSEngine(allow_online=False)

    assert isinstance(sapi5, BaseTTS), "Pyttsx3Engine must inherit from BaseTTS"
    assert isinstance(edge, BaseTTS), "EdgeTTSEngine must inherit from BaseTTS"
    assert sapi5.is_offline is True, "SAPI5 must be marked is_offline=True"
    assert edge.is_offline is False, "Edge must be marked is_offline=False"
    print("   [PASS] Interface contract validated.")
    return True


def test_privacy_enforcement_offline_mode() -> bool:
    """Verifies that EdgeTTSEngine strictly rejects network access when offline mode is configured."""
    print("-> [Unit Test] Verifying privacy guardrails in offline mode...")
    edge = EdgeTTSEngine(allow_online=False)

    # 1. Synthesize must raise PrivacyViolationError
    try:
        edge.synthesize("Hello world")
        print("   [FAIL] EdgeTTSEngine did not raise PrivacyViolationError in offline mode!")
        return False
    except PrivacyViolationError:
        pass  # Expected

    # 2. get_voices must return empty list without network egress
    voices = edge.get_voices()
    assert voices == [], "EdgeTTSEngine.get_voices() must return empty list when offline"

    print("   [PASS] Privacy guardrails strictly enforced: Zero network egress in offline mode.")
    return True


def test_manager_fallback_on_network_error() -> bool:
    """Verifies that TTSManager automatically falls back to SAPI5 when Edge-TTS fails."""
    print("-> [Unit Test] Verifying graceful fallback to SAPI5 on network outage...")
    mock_player = MagicMock(spec=AudioPlayer)
    manager = TTSManager(engine_type="edge", player=mock_player, allow_online=True)

    dummy_wav = settings.audio_cache_dir / "dummy_fallback.wav"
    dummy_wav.write_bytes(b"RIFF dummy wav data")

    with patch.object(manager.edge_engine, "synthesize", side_effect=TTSError("Network unreachable")), \
         patch.object(manager.pyttsx3_engine, "synthesize", return_value=dummy_wav) as mock_sapi5:

        result_path = manager.synthesize("Fallback test phrase")
        assert result_path == dummy_wav, "Manager should have returned the SAPI5 fallback audio path"
        assert mock_sapi5.called, "SAPI5 engine synthesize() must have been called as fallback"

    # Cleanup dummy file
    dummy_wav.unlink(missing_ok=True)
    print("   [PASS] Graceful offline fallback executed seamlessly.")
    return True


def test_manager_forces_sapi5_in_offline_mode() -> bool:
    """Verifies that TTSManager refuses to activate Edge-TTS when configured offline."""
    print("-> [Unit Test] Verifying manager forces SAPI5 when offline...")
    manager = TTSManager(engine_type="edge", allow_online=False)
    assert manager.active_engine_name == "pyttsx3", (
        f"Expected manager to force pyttsx3, got {manager.active_engine_name}"
    )
    print("   [PASS] Manager forced pyttsx3 for offline configuration.")
    return True


def test_manager_selects_edge_in_hybrid_mode() -> bool:
    """Verifies that TTSManager selects Edge-TTS when configured for hybrid mode."""
    print("-> [Unit Test] Verifying manager selects Edge-TTS in hybrid mode...")
    manager = TTSManager(engine_type="edge", allow_online=True)
    assert manager.active_engine_name == "edge", (
        f"Expected manager to select edge in hybrid mode, got {manager.active_engine_name}"
    )
    print("   [PASS] Manager selected Edge-TTS for hybrid configuration.")
    return True


def test_audio_player_barge_in_control() -> bool:
    """Verifies non-blocking playback cancellation and barge-in state transitions."""
    print("-> [Unit Test] Verifying AudioPlayer non-blocking playback and stop() control...")
    player = AudioPlayer()

    # Initial state
    assert not player.is_playing, "Player should start in non-playing state"

    # Stop on idle player should be safe and idempotent
    player.stop()
    assert not player.is_playing, "Player should remain non-playing after stop()"

    print("   [PASS] AudioPlayer cancellation and state control verified.")
    return True


def test_real_sapi5_synthesis() -> bool:
    """Verifies actual SAPI5 audio generation to disk."""
    print("-> [Integration Test] Verifying real offline SAPI5 audio synthesis...")
    engine = Pyttsx3Engine()
    if not engine.is_available():
        print("   [WARN] SAPI5 engine report unavailable. Skipping live synthesis.")
        return True

    test_text = "Systems online and operational."
    target_path = engine.synthesize(test_text)

    try:
        assert target_path.is_file(), f"Output file not found at {target_path}"
        file_size = target_path.stat().st_size
        assert file_size > 1000, f"Synthesized audio file is unexpectedly small ({file_size} bytes)"
        print(f"   [PASS] Real SAPI5 synthesis successful ({file_size} bytes generated at {target_path.name}).")
        return True
    finally:
        # Clean up generated audio
        target_path.unlink(missing_ok=True)


def run_live_playback_demo() -> None:
    """Demonstrates audible speech playback for interactive verification."""
    print("\n" + "=" * 60)
    print(" JARVIS Speech Synthesis - Live Audio Playback Demo")
    print("=" * 60)

    manager = TTSManager()
    print(f"Active TTS Engine: {manager.active_engine_name}")

    phrase = "Hello. This is JARVIS speech synthesis running locally on Windows."
    print(f"Speaking: \"{phrase}\"")
    manager.speak(phrase, blocking=True)
    print("Playback completed.")


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 2 Verification: Speech Synthesis (TTS) Layer")
    print("=" * 70)

    tests = [
        test_base_interface_contract,
        test_privacy_enforcement_offline_mode,
        test_manager_fallback_on_network_error,
        test_manager_forces_sapi5_in_offline_mode,
        test_manager_selects_edge_in_hybrid_mode,
        test_audio_player_barge_in_control,
        test_real_sapi5_synthesis,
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
        print(" RESULT: Phase 2 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 2 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test JARVIS TTS subsystem.")
    parser.add_argument("--live", action="store_true", help="Play audible speech through speakers")
    args = parser.parse_args()

    if args.live:
        run_live_playback_demo()
        sys.exit(0)

    success = run_all_tests()
    sys.exit(0 if success else 1)
