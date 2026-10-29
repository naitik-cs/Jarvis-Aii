"""
Live speech transcription test for Faster-Whisper tiny.en.
Synthesizes reference speech and validates local offline transcription accuracy.
"""

from pathlib import Path
import sys
import wave

from jarvis.stt.whisper_engine import FasterWhisperEngine
from jarvis.tts.pyttsx3_engine import Pyttsx3Engine
from jarvis.utils.logger import setup_logging


def test_real_speech_transcription() -> bool:
    print("=" * 70)
    print(" JARVIS Local STT Verification: Faster-Whisper tiny.en")
    print("=" * 70)

    # 1. Synthesize reference spoken phrase using offline SAPI5
    test_phrase = "what time is it right now"
    print(f"-> [1/4] Synthesizing reference speech phrase: \"{test_phrase}\"...")
    tts = Pyttsx3Engine()
    wav_path = tts.synthesize(test_phrase)
    print(f"   Audio generated at: {wav_path.name} ({wav_path.stat().st_size} bytes)")

    try:
        # 2. Read 16-bit mono PCM bytes
        print("-> [2/4] Reading 16-bit PCM audio frames from generated WAV...")
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            n_frames = wf.getnframes()
            pcm_bytes = wf.readframes(n_frames)

        print(f"   Audio Format: {sample_rate}Hz, {channels}ch, {sample_width * 8}-bit ({len(pcm_bytes)} bytes)")

        # 3. Initialize FasterWhisperEngine and verify model files are cached
        print("-> [3/4] Initializing FasterWhisperEngine and checking local cache...")
        stt = FasterWhisperEngine()
        assert stt.is_model_downloaded(), "Faster-Whisper model tiny.en is not detected in local cache!"
        print("   Local cache confirmed. Enforcing offline execution.")

        # 4. Transcribe audio locally
        print("-> [4/4] Transcribing speech audio via local faster-whisper tiny.en (INT8 on CPU)...")
        recognized_text = stt.transcribe(pcm_bytes, sample_rate=sample_rate).strip()
        print(f"\n   [Result] Spoken Input   : \"{test_phrase}\"")
        print(f"   [Result] Recognized Text: \"{recognized_text}\"\n")

        # Compare normalized text
        norm_expected = test_phrase.lower().replace("?", "").replace(".", "").strip()
        norm_recognized = recognized_text.lower().replace("?", "").replace(".", "").strip()

        # Check if words match or overlap closely
        expected_words = set(norm_expected.split())
        recognized_words = set(norm_recognized.split())
        intersection = expected_words.intersection(recognized_words)
        match_rate = len(intersection) / len(expected_words)

        print(f"   Word match rate: {match_rate * 100:.1f}% (Matching words: {sorted(intersection)})")
        assert match_rate >= 0.75, f"Transcription match rate too low: '{recognized_text}' vs '{test_phrase}'"

        print("=" * 70)
        print(" RESULT: Real speech transcription PASSED successfully!")
        print("=" * 70)
        return True

    finally:
        # Clean up temporary test audio
        if wav_path.is_file():
            wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    setup_logging(log_level="WARNING")
    success = test_real_speech_transcription()
    sys.exit(0 if success else 1)
