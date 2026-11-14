"""
JARVIS AI Voice Assistant - Main Application Entrypoint.
Orchestrates offline and hybrid voice workflows on Windows x64.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import webbrowser

from config import settings
from jarvis.audio.capture import AudioCapture
from jarvis.audio.player import AudioPlayer
from jarvis.audio.vad import VoiceActivityDetector
from jarvis.llm.context_manager import ContextManager
from jarvis.llm.ollama_client import OllamaClient
from jarvis.orchestrator import AssistantOrchestrator, AssistantState
from jarvis.stt.whisper_engine import FasterWhisperEngine
from jarvis.tools.registry import default_registry
from jarvis.tools.system_control import resolve_executable_path
from jarvis.tts.manager import TTSManager
from jarvis.ui.events import HUDEventBus
from jarvis.ui.server import HUDServer
from jarvis.utils.lock import SingleInstanceLock
from jarvis.utils.logger import get_logger, setup_logging
from jarvis.wake_word.detector import OpenWakeWordDetector

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BANNER = r"""
     _   _    ______     __   ______   _____ 
    | | / \  |  _ \ \   / /  |  ____| / ____|
    | |/ _ \ | |_) \ \_/ /   | |__    \___ \ 
_   | / ___ \|  _ < \   /    |  __|    ___) |
| |_| / /   \ \ | \ \| |     | |____  |____/ 
 \___/_/     \_\_|  \_\_|    |______|        
   Privacy-First Local AI Assistant (Windows x64)
"""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="JARVIS: Local Voice Assistant powered by Ollama and Llama 3.2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "hybrid"],
        default=settings.mode,
        help="Operational mode: 'offline' (100 percent on-device, SAPI5 TTS) or 'hybrid' (Edge-TTS, DDG search)",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Run in interactive CLI terminal mode without microphone or wake-word detection",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable speech synthesis playback (text-only response output)",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable the visual HUD interface window and local server",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable detailed debug logs to console and logfile",
    )
    parser.add_argument(
        "--model",
        default=settings.ollama_model,
        help=f"Ollama model name (default: {settings.ollama_model})",
    )
    return parser.parse_args()


def print_status_summary(
    mode: str,
    text_only: bool,
    model: str,
    active_engine: str | None = None,
    hud_url: str | None = None,
) -> None:
    print(BANNER)
    print("-" * 65)
    print(f" OPERATIONAL PROFILE : {mode.upper()}")

    engine_name = (active_engine or ("pyttsx3" if mode == "offline" else "edge")).lower()
    if engine_name == "edge":
        engine_desc = "Microsoft Edge Neural TTS (edge)"
    elif engine_name == "pyttsx3":
        engine_desc = "Windows SAPI5 (pyttsx3)"
    else:
        engine_desc = engine_name

    if mode == "offline":
        print(" PRIVACY GUARANTEE   : 100% Local / Zero Network Egress")
        print(f" SPEECH SYNTHESIS    : {engine_desc}")
        print(" WEB SEARCH          : Disabled (Offline Protection)")
    else:
        print(" PRIVACY GUARANTEE   : Hybrid (TTS & Search use HTTPS; LLM local)")
        print(f" SPEECH SYNTHESIS    : {engine_desc}")
        print(" WEB SEARCH          : Enabled (DuckDuckGo)")

    print(f" LLM REASONING       : Ollama ({model})")
    print(f" INTERACTION MODE    : {'Terminal CLI' if text_only else 'Hands-free Voice (Wake Word)'}")
    if not text_only:
        print(f" WAKE WORD           : 'Hey Jarvis'")
        print(f" VISUAL HUD          : {hud_url if hud_url else 'Disabled'}")
    print("-" * 65)


def launch_hud_window(url: str, logger: Any) -> None:
    """
    Opens the HUD page in Microsoft Edge app mode using resolve_executable_path with shell=False.
    Falls back to the default web browser if Edge cannot be launched.
    """
    edge_path = resolve_executable_path("msedge.exe") or resolve_executable_path("edge")
    launched = False

    if edge_path and os.path.isfile(edge_path):
        try:
            subprocess.Popen([edge_path, f"--app={url}", "--window-size=520,680"], shell=False)
            launched = True
            logger.info("Launched Visual HUD in Microsoft Edge app mode.")
        except Exception as e:
            logger.warning(f"Could not launch Edge app mode: {e}")

    if not launched:
        try:
            webbrowser.open(url)
            logger.info("Launched Visual HUD in default system browser.")
        except Exception as e:
            logger.warning(f"Could not open browser for HUD: {e}")


def run_text_cli_loop(orchestrator: AssistantOrchestrator) -> None:
    """Runs interactive terminal chat loop."""
    print("\n[JARVIS CLI Mode Active. Type 'exit' or 'quit' to close.]\n")

    while True:
        try:
            user_input = input("You > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("\nJARVIS: Goodbye, sir.")
                break

            print("\nJARVIS is thinking...")
            response = orchestrator.process_text_input(user_input)
            print(f"\nJARVIS > {response}\n")

        except (KeyboardInterrupt, EOFError):
            print("\n\nJARVIS: Session terminated. Have a productive day.")
            break


def run_voice_loop(orchestrator: AssistantOrchestrator) -> None:
    """Runs continuous hands-free voice detection loop."""
    def on_state(old_s: AssistantState, new_s: AssistantState) -> None:
        if new_s == AssistantState.LISTENING:
            print("\n[•] Wake word detected! Listening for your command...")
        elif new_s == AssistantState.TRANSCRIBING:
            print("[•] Transcribing speech...")
        elif new_s == AssistantState.THINKING:
            print("[•] Reasoning with Llama 3.2...")
        elif new_s == AssistantState.TOOL_EXECUTION:
            print("[•] Executing allowlisted tool action...")
        elif new_s == AssistantState.CONFIRMING:
            print("[•] Awaiting spoken confirmation (Say 'yes' or 'no')...")
        elif new_s == AssistantState.SPEAKING:
            print("[•] Speaking response (Acoustic Echo Barrier active)...")
        elif new_s == AssistantState.IDLE and old_s != AssistantState.IDLE:
            print("\n[•] Ready. Listening for 'Hey Jarvis'...\n")

    def on_speech(transcript: str) -> None:
        print(f"You > {transcript}")

    def on_sentence(sentence: str) -> None:
        print(f"JARVIS > {sentence}")

    orchestrator.on_state_change = on_state
    orchestrator.on_speech_recognized = on_speech
    orchestrator.on_response_sentence = on_sentence

    orchestrator.start()
    print("\n[•] JARVIS voice loop active. Say 'Hey Jarvis' to activate. Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nShutting down JARVIS...")
    finally:
        orchestrator.stop()
        print("JARVIS has been safely shut down.")


def main() -> None:
    args = parse_arguments()

    # Configure logging level
    log_level = "DEBUG" if args.debug else settings.log_level
    setup_logging(log_level=log_level)
    logger = get_logger("jarvis.main")

    # Single-instance guard: Prevent multiple JARVIS instances from conflicting
    instance_lock = SingleInstanceLock()
    if not instance_lock.acquire():
        print(
            "\n[ERROR] Another instance of JARVIS is already running.\n"
            "Only one instance may run at a time to prevent audio device and command conflicts.\n"
            "Exiting.\n"
        )
        sys.exit(1)

    try:
        # Configure operational profile explicitly based on --mode
        is_offline = (args.mode == "offline")
        tts_engine_type = "pyttsx3" if is_offline else "edge"
        allow_online = not is_offline

        default_registry.is_offline = is_offline
        audio_player = AudioPlayer()
        tts_manager = TTSManager(
            engine_type=tts_engine_type,
            player=audio_player,
            allow_online=allow_online,
        )
        context_manager = ContextManager()

        # Initialize Visual HUD Interface if enabled (voice mode without --no-ui)
        hud_server: HUDServer | None = None
        event_bus: HUDEventBus | None = None
        hud_url: str | None = None
        ui_enabled = not args.no_ui and settings.enable_hud and not args.text_only

        if ui_enabled:
            event_bus = HUDEventBus()
            hud_server = HUDServer(
                event_bus=event_bus,
                port=settings.hud_port,
                mode=args.mode,
            )
            hud_server.start()
            theme = settings.hud_theme if settings.hud_theme in ("iris", "aqua", "lime", "rose") else "iris"
            hud_url = f"{hud_server.url}/?theme={theme}"
            launch_hud_window(hud_url, logger)

        print_status_summary(
            args.mode,
            args.text_only,
            args.model,
            tts_manager.active_engine_name,
            hud_url=hud_url,
        )

        # Pre-flight: Check local Ollama service availability
        ollama_client = OllamaClient(model=args.model)
        if not ollama_client.is_available():
            print(
                "\n[ERROR] Unable to connect to local Ollama service at "
                f"{settings.ollama_base_url}.\n"
                "Please ensure Ollama is installed and running:\n"
                "  1. Start Ollama from your Windows Start Menu, or\n"
                "  2. Run 'ollama serve' in another terminal.\n"
            )
            sys.exit(1)

        print("[•] Pre-warming LLM into memory (llama3.2 keep-alive 30m)...")
        ollama_client.warm_up()

        enable_voice = not args.no_voice
        orchestrator = AssistantOrchestrator(
            ollama=ollama_client,
            tts=tts_manager,
            player=audio_player,
            context=context_manager,
            registry=default_registry,
            enable_voice_output=enable_voice,
            event_bus=event_bus,
        )

        if not args.text_only:
            print("[•] Preloading wake word model and Whisper STT model into memory...")
            orchestrator.preload_models()

        if args.text_only:
            run_text_cli_loop(orchestrator)
        else:
            run_voice_loop(orchestrator)
    finally:
        if hud_server is not None:
            hud_server.stop()
        instance_lock.release()


if __name__ == "__main__":
    main()
