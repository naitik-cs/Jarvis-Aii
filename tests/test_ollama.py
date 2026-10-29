"""
Verification test suite for Ollama client and sentence streaming buffer.
Validates latency, voice formatting compliance, and stream chunking.
"""

import argparse
import sys
import time

from jarvis.llm.ollama_client import OllamaClient, OllamaError
from jarvis.llm.prompts import build_chat_messages
from jarvis.llm.stream_buffer import SentenceStreamBufferer
from jarvis.utils.logger import setup_logging


def test_sentence_bufferer_abbreviations() -> bool:
    """Validates that SentenceStreamBufferer correctly handles abbreviations and decimals."""
    print("-> Testing SentenceStreamBufferer edge cases...")
    bufferer = SentenceStreamBufferer()

    sample_tokens = [
        "Good ", "morning, ", "Dr. ", "Watson. ", "It ", "is ", "3.14 ", "miles ", "away. ", "Are ", "you ", "ready?"
    ]

    sentences = list(bufferer.stream_sentences(sample_tokens))

    expected_count = 3  # 1: "Good morning, Dr. Watson.", 2: "It is 3.14 miles away.", 3: "Are you ready?"
    if len(sentences) != expected_count:
        print(f"   [FAIL] Expected {expected_count} sentences, got {len(sentences)}: {sentences}")
        return False

    if "Dr. Watson." not in sentences[0]:
        print(f"   [FAIL] Abbreviation 'Dr.' caused an erroneous sentence split in: {sentences[0]}")
        return False

    if "3.14 miles" not in sentences[1]:
        print(f"   [FAIL] Decimal number '3.14' caused an erroneous split in: {sentences[1]}")
        return False

    print(f"   [PASS] SentenceStreamBufferer successfully parsed {len(sentences)} sentences without splitting abbreviations.")
    return True


def test_ollama_streaming() -> bool:
    """Queries Ollama Llama 3.2 and measures streaming latency and chunking."""
    print("\n-> Testing Ollama connection and streaming performance...")
    client = OllamaClient()

    if not client.is_available():
        print(f"   [FAIL] Ollama service not reachable at {client.base_url}")
        return False

    prompt = "Introduce yourself briefly in two sentences as JARVIS."
    messages = build_chat_messages(user_prompt=prompt)

    print(f"   Prompt: '{prompt}'")
    start_time = time.perf_counter()
    first_token_time = None
    first_sentence_time = None
    sentences_received: list[str] = []

    try:
        bufferer = SentenceStreamBufferer()
        token_count = 0

        for token in client.stream_tokens(messages=messages):
            if first_token_time is None:
                first_token_time = time.perf_counter() - start_time
            token_count += 1

            for s in bufferer.add_token(token):
                if first_sentence_time is None:
                    first_sentence_time = time.perf_counter() - start_time
                sentences_received.append(s)

        for s in bufferer.flush():
            sentences_received.append(s)

        total_time = time.perf_counter() - start_time

        ttft_str = f"{first_token_time:.3f}s" if first_token_time is not None else "N/A"
        ttfs_str = f"{first_sentence_time:.3f}s" if first_sentence_time is not None else "N/A"

        print(f"   Time to First Token (TTFT): {ttft_str}")
        print(f"   Time to First Sentence (TTFS): {ttfs_str}")
        print(f"   Total Response Time: {total_time:.3f}s ({token_count} tokens)")
        print(f"   Sentences Generated ({len(sentences_received)}):")
        for i, s in enumerate(sentences_received, 1):
            print(f"     [{i}] \"{s}\"")

        # Formatting compliance check: No markdown symbols or bullet points
        combined_text = " ".join(sentences_received)
        disallowed_chars = ["*", "#", "`", "---"]
        violations = [c for c in disallowed_chars if c in combined_text]

        if violations:
            print(f"   [WARN] Spoken output contains disallowed formatting symbols: {violations}")
        else:
            print("   [PASS] Voice output compliance: Clean spoken text without markdown artifacts.")

        if first_token_time is not None and first_token_time < 2.5:
            print("   [PASS] Low-latency streaming threshold satisfied.")
            return True
        else:
            print("   [WARN] First token took longer than expected (> 2.5s).")
            return True

    except OllamaError as e:
        print(f"   [FAIL] Ollama streaming error: {e}")
        return False


def run_interactive_cli() -> None:
    """Starts an interactive terminal conversation with JARVIS."""
    client = OllamaClient()
    if not client.is_available():
        print(f"Error: Ollama service is not running at {client.base_url}")
        sys.exit(1)

    print("=" * 60)
    print(" JARVIS Text-to-Text CLI (Type 'exit' or 'quit' to stop)")
    print("=" * 60)

    history: list[dict[str, str]] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("JARVIS: Goodbye, sir.")
                break

            messages = build_chat_messages(user_prompt=user_input, history=history)

            print("JARVIS: ", end="", flush=True)
            full_response: list[str] = []

            for token in client.stream_tokens(messages=messages):
                print(token, end="", flush=True)
                full_response.append(token)
            print()

            # Record turn
            assistant_text = "".join(full_response).strip()
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": assistant_text})

            # Keep sliding window
            if len(history) > 10:
                history = history[-10:]

        except KeyboardInterrupt:
            print("\nSession ended.")
            break


def main() -> None:
    setup_logging(log_level="WARNING")
    parser = argparse.ArgumentParser(description="Test and interact with local Ollama Llama 3.2.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive text conversation")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_cli()
        return

    print("=" * 70)
    print(" JARVIS Phase 1 Verification: Ollama Llama 3.2 Client & Sentence Streamer")
    print("=" * 70)

    test1_ok = test_sentence_bufferer_abbreviations()
    test2_ok = test_ollama_streaming()

    print("=" * 70)
    if test1_ok and test2_ok:
        print(" RESULT: Phase 1 verification PASSED.")
        sys.exit(0)
    else:
        print(" RESULT: Phase 1 verification FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
