"""
Central Assistant Orchestrator for JARVIS.
Integrates AudioCapture, WakeWord, VAD, STT, LLM reasoning, safe tool execution,
TTS speech synthesis, and acoustic echo protection into an event-driven voice pipeline.
"""

from collections.abc import Callable
from enum import Enum
import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any

from config import settings
from jarvis.audio.capture import AudioCapture
from jarvis.audio.player import AudioPlayer
from jarvis.audio.vad import VoiceActivityDetector
from jarvis.llm.context_manager import ContextManager
from jarvis.llm.ollama_client import OllamaClient
from jarvis.llm.stream_buffer import SentenceStreamBufferer
from jarvis.stt.base import BaseSTT
from jarvis.stt.whisper_engine import FasterWhisperEngine
from jarvis.tools.intent import (
    FastPathDecision,
    filter_system_metrics,
    get_matching_tool_names,
    resolve_fast_path,
)
from jarvis.tools.registry import ToolRegistry, default_registry
from jarvis.tools.safety import default_console_confirmation_handler
from jarvis.tts.manager import TTSManager
from jarvis.ui.envelope import compute_audio_envelope
from jarvis.ui.events import HUDEventBus
from jarvis.utils.logger import get_logger
from jarvis.wake_word.base import BaseWakeWord
from jarvis.wake_word.chime import play_activation_chime
from jarvis.wake_word.detector import OpenWakeWordDetector

logger = get_logger("jarvis.orchestrator")


class AssistantState(str, Enum):
    """Lifecycle states of the JARVIS assistant."""
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    CONFIRMING = "CONFIRMING"
    TOOL_EXECUTION = "TOOL_EXECUTION"
    SPEAKING = "SPEAKING"
    COOLDOWN = "COOLDOWN"
    ERROR = "ERROR"


class AssistantOrchestrator:
    """
    Main controller and event loop orchestrating the JARVIS voice assistant.
    Coordinates audio capture, wake detection, VAD, STT, Ollama, tools, and TTS.
    """

    def __init__(
        self,
        capture: AudioCapture | None = None,
        vad: VoiceActivityDetector | None = None,
        wake_detector: BaseWakeWord | None = None,
        stt: BaseSTT | None = None,
        ollama: OllamaClient | None = None,
        tts: TTSManager | None = None,
        player: AudioPlayer | None = None,
        context: ContextManager | None = None,
        registry: ToolRegistry | None = None,
        confirmation_handler: Callable[[str], bool] | None = None,
        enable_voice_output: bool = True,
        play_chime_on_wake: bool = True,
        cooldown_ms: int = 400,
        event_bus: HUDEventBus | None = None,
    ) -> None:
        self.player = player or AudioPlayer()
        self.tts = tts or TTSManager(player=self.player)
        self.ollama = ollama or OllamaClient()
        self.context = context or ContextManager()
        self.registry = registry or default_registry
        self.enable_voice_output = enable_voice_output
        self.play_chime_on_wake = play_chime_on_wake
        self.cooldown_ms = cooldown_ms
        self.event_bus = event_bus

        self.confirmation_handler = confirmation_handler
        if self.confirmation_handler is None:
            if self.enable_voice_output:
                self.confirmation_handler = self.spoken_confirmation_handler
            else:
                self.confirmation_handler = default_console_confirmation_handler

        self.vad = vad or VoiceActivityDetector(
            speech_threshold_rms=settings.vad_speech_threshold_rms,
            silence_timeout_ms=settings.vad_silence_timeout_ms,
        )
        self.stt = stt or FasterWhisperEngine()
        self.wake_detector = wake_detector or OpenWakeWordDetector()
        self.capture = capture or AudioCapture()

        # State management
        self._state = AssistantState.IDLE
        self._state_lock = threading.Lock()

        # Thread coordination
        self._is_running = False
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=150)
        self._worker_thread: threading.Thread | None = None

        # Observer callbacks
        self.on_state_change: Callable[[AssistantState, AssistantState], Any] | None = None
        self.on_speech_recognized: Callable[[str], Any] | None = None
        self.on_response_sentence: Callable[[str], Any] | None = None
        self.on_tool_executed: Callable[[str, dict[str, Any], str], Any] | None = None

    @property
    def state(self) -> AssistantState:
        """Returns the current operational state."""
        with self._state_lock:
            return self._state

    def set_state(self, new_state: AssistantState) -> None:
        """Transitions to a new state and notifies observers."""
        with self._state_lock:
            old_state = self._state
            if old_state == new_state:
                return
            self._state = new_state

        logger.info(f"State transition: {old_state.value} -> {new_state.value}")
        if self.on_state_change:
            try:
                self.on_state_change(old_state, new_state)
            except Exception as e:
                logger.debug(f"Error in on_state_change observer: {e}")

        if self.event_bus:
            self.event_bus.publish({"type": "state", "state": new_state.value})

        if new_state == AssistantState.IDLE:
            self._drain_audio_and_clear_wake_buffers()

    def _drain_audio_and_clear_wake_buffers(self) -> None:
        """Empties the audio queue and clears wake model buffers on entering IDLE."""
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        if hasattr(self.wake_detector, "clear_buffers"):
            self.wake_detector.clear_buffers()
        elif hasattr(self.wake_detector, "reset"):
            self.wake_detector.reset()

        if hasattr(self.wake_detector, "_model") and self.wake_detector._model is not None:
            if hasattr(self.wake_detector._model, "reset"):
                self.wake_detector._model.reset()

    def _audio_listener_callback(self, frame: bytes) -> None:
        """Subscribed listener callback receiving PCM frames from AudioCapture."""
        if not self._is_running:
            return
        try:
            self._audio_queue.put_nowait(frame)
        except queue.Full:
            # Drop oldest frame if worker falls behind to prevent memory leak
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass

    def start(self) -> None:
        """Starts the background audio processing worker and microphone capture."""
        if self._is_running:
            return

        logger.info("Starting JARVIS Assistant Orchestrator...")
        self._is_running = True
        self._stop_event.clear()
        self.set_state(AssistantState.IDLE)
        self._drain_audio_and_clear_wake_buffers()

        # Connect audio listener
        self.capture.add_listener(self._audio_listener_callback)
        self.capture.start()

        # Launch background audio processing thread
        self._worker_thread = threading.Thread(
            target=self._orchestration_loop,
            daemon=True,
            name="JarvisOrchestratorWorker",
        )
        self._worker_thread.start()
        logger.info("JARVIS Assistant Orchestrator active and listening for wake word.")

    def stop(self) -> None:
        """Stops the orchestrator, cleans up audio streams, and stops playback."""
        if not self._is_running:
            return

        logger.info("Stopping JARVIS Assistant Orchestrator...")
        self._is_running = False
        self._stop_event.set()

        self.capture.remove_listener(self._audio_listener_callback)
        self.capture.stop()
        self.player.stop()

        if self._worker_thread and self._worker_thread.is_alive():
            if threading.current_thread() != self._worker_thread:
                self._worker_thread.join(timeout=2.0)

        self.set_state(AssistantState.IDLE)
        logger.info("JARVIS Assistant Orchestrator stopped.")

    def _orchestration_loop(self) -> None:
        """Worker thread processing audio frames through wake detection and VAD endpointing."""
        speech_frames: list[bytes] = []
        listening_start_time = 0.0
        max_listen_seconds = 12.0

        while self._is_running:
            try:
                frame = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            current_state = self.state

            # --- State: IDLE (Continuous wake-word listening) ---
            if current_state == AssistantState.IDLE:
                try:
                    wake_result = self.wake_detector.process_frame(frame)
                    wake_detected = wake_result.detected
                except Exception as e:
                    logger.debug(f"Wake detector error: {e}")
                    wake_detected = False

                if wake_detected:
                    logger.info("Wake word detected! Activating JARVIS...")
                    # One-breath commands: do NOT block or mute microphone for the chime
                    if self.play_chime_on_wake:
                        play_activation_chime(player=self.player, blocking=False)

                    self.set_state(AssistantState.LISTENING)
                    self.vad.reset()
                    speech_frames.clear()
                    listening_start_time = time.time()
                    max_rms_observed = 0.0
                    speech_onset_logged = False

            # --- State: LISTENING (Collecting speech until VAD endpointing) ---
            elif current_state == AssistantState.LISTENING:
                speech_frames.append(frame)
                vad_result = self.vad.process_frame(frame)
                if vad_result.rms > max_rms_observed:
                    max_rms_observed = vad_result.rms

                if self.event_bus:
                    norm_level = round(min(1.0, max(0.0, vad_result.rms / 1500.0)), 3)
                    self.event_bus.publish_level({"type": "mic_level", "level": norm_level})

                # Diagnostic: log speech onset once when speech becomes active
                if self.vad.is_speech_active and not speech_onset_logged:
                    speech_onset_logged = True
                    if self.vad.using_silero:
                        det_info = (
                            f"Silero VAD (prob={vad_result.speech_probability:.3f} >= "
                            f"threshold {self.vad.silero_threshold:.2f}, RMS: {vad_result.rms:.1f})"
                        )
                    else:
                        det_info = f"RMS Energy (RMS: {vad_result.rms:.1f} >= threshold {self.vad.speech_threshold_rms:.1f})"
                    logger.info(f"VAD speech onset detected via {det_info}.")

                # Check if silence endpointing occurred
                if vad_result.is_endpoint:
                    speech_endpoint_time = time.perf_counter()
                    logger.info(
                        f"VAD speech endpoint reached: {len(speech_frames)} frames collected "
                        f"(peak RMS: {max_rms_observed:.1f})."
                    )
                    audio_data = b"".join(speech_frames)
                    speech_frames.clear()
                    self._process_recorded_audio(audio_data, speech_endpoint_time=speech_endpoint_time)

                # Timeout fallback: user triggered wake word but did not speak
                elif (time.time() - listening_start_time) > max_listen_seconds:
                    if not self.vad.is_speech_active:
                        logger.info(
                            f"Listening timed out with no speech detected after {max_listen_seconds:.1f}s "
                            f"(Peak RMS observed: {max_rms_observed:.1f}, "
                            f"Threshold: {self.vad.speech_threshold_rms:.1f}). Returning to IDLE."
                        )
                        speech_frames.clear()
                        self.set_state(AssistantState.IDLE)
                    else:
                        # Max speech duration reached; transcribe what we have
                        logger.info(
                            f"Maximum speech duration reached ({len(speech_frames)} frames collected, "
                            f"peak RMS: {max_rms_observed:.1f}). Processing speech."
                        )
                        audio_data = b"".join(speech_frames)
                        speech_frames.clear()
                        self._process_recorded_audio(audio_data)

            # In other states (THINKING, SPEAKING, COOLDOWN), audio frames are ignored
            else:
                speech_frames.clear()

    def preload_models(self) -> None:
        """Preloads wake word and Faster-Whisper models into memory at startup."""
        logger.info("Preloading wake word and STT models...")
        if hasattr(self.wake_detector, "load_model"):
            try:
                self.wake_detector.load_model()
            except Exception as e:
                logger.warning(f"Could not preload wake word model: {e}")
        if hasattr(self.stt, "load_model"):
            try:
                self.stt.load_model()
            except Exception as e:
                logger.warning(f"Could not preload STT model: {e}")

    def _process_recorded_audio(self, audio_data: bytes, speech_endpoint_time: float | None = None) -> None:
        """Transcribes recorded audio and routes through the reasoning and speech pipeline."""
        self.set_state(AssistantState.TRANSCRIBING)
        t_transcribe_end = None

        try:
            transcript = self.stt.transcribe(audio_data).strip()
            t_transcribe_end = time.perf_counter()
        except Exception as e:
            logger.error(f"Speech transcription failed: {e}")
            transcript = ""

        if not transcript:
            logger.info("Empty transcription or noise. Returning to IDLE.")
            self.set_state(AssistantState.IDLE)
            return

        # Strip leading "hey jarvis" / "jarvis" to support one-breath commands
        clean_transcript = re.sub(r"^(hey\s+)?jarvis[,.!? ]*\s*", "", transcript, flags=re.IGNORECASE).strip()
        if not clean_transcript:
            logger.info(f"Utterance was solely wake phrase ('{transcript}'). Awaiting user command.")
            self.set_state(AssistantState.LISTENING)
            return

        transcript = clean_transcript
        logger.info(f"User Spoken Utterance: \"{transcript}\"")
        if self.on_speech_recognized:
            try:
                self.on_speech_recognized(transcript)
            except Exception as e:
                logger.debug(f"Error in on_speech_recognized callback: {e}")

        if self.event_bus:
            self.event_bus.publish({"type": "user_text", "text": transcript})

        # Compute STT latency in ms if speech endpoint time was tracked
        ms_stt = int((t_transcribe_end - speech_endpoint_time) * 1000) if (speech_endpoint_time and t_transcribe_end) else 0
        timing_tracker = {
            "transcript_ready_time": t_transcribe_end or time.perf_counter(),
            "ms_stt": ms_stt,
        }

        # Process the transcribed text through reasoning & speech pipeline
        self.process_text_input(transcript, timing_tracker=timing_tracker)

    def spoken_confirmation_handler(self, action_description: str) -> bool:
        """
        Asks the user for spoken confirmation via TTS, then listens for yes/no
        using the existing capture, VAD, and STT pipeline.
        Treats silence, timeout, or anything unclear as NO (declined).
        """
        logger.info(f"Initiating spoken confirmation for: {action_description}")
        prev_state = self.state
        self.set_state(AssistantState.CONFIRMING)

        prompt_text = "Are you sure you want me to perform this action? Please say yes or no."
        desc_lower = action_description.lower()
        if "launch_approved_app" in desc_lower:
            prompt_text = "Are you sure you want me to launch this application? Please say yes or no."
            for app in ["notepad", "calculator", "calc", "vscode", "code", "browser", "edge", "explorer", "paint"]:
                if app in desc_lower:
                    prompt_text = f"Are you sure you want me to open {app}? Please say yes or no."
                    break
        elif "set_system_volume" in desc_lower:
            prompt_text = "Are you sure you want me to adjust the system volume? Please say yes or no."

        # 1. Speak prompt aloud using TTS
        try:
            self.capture.mute()
            audio_path = self.tts.synthesize(prompt_text)
            if audio_path and Path(audio_path).is_file():
                self.set_state(AssistantState.SPEAKING)
                envelope = []
                try:
                    envelope = compute_audio_envelope(audio_path, interval_ms=50)
                except Exception:
                    pass
                if self.event_bus:
                    if envelope:
                        self.event_bus.publish({"type": "speech_envelope", "values": envelope, "interval_ms": 50})
                    self.event_bus.publish({"type": "assistant_text", "text": prompt_text})
                self.player.play(audio_path, blocking=True, auto_cleanup=True)
        except Exception as e:
            logger.warning(f"Error speaking confirmation prompt: {e}")
        finally:
            # Drain queue and unmute mic with small cooldown
            time.sleep(0.15)
            while not self._audio_queue.empty():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break
            self.capture.unmute(cooldown_ms=150)
            self.set_state(AssistantState.LISTENING)

        # 2. Listen for spoken response (VAD + STT)
        self.vad.reset()
        speech_frames: list[bytes] = []
        start_time = time.time()
        timeout_seconds = 6.0
        confirmed = False

        while (time.time() - start_time) < timeout_seconds and not self._stop_event.is_set():
            try:
                frame = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            vad_result = self.vad.process_frame(frame)
            if self.event_bus:
                norm_level = round(min(1.0, max(0.0, vad_result.rms / 1500.0)), 3)
                self.event_bus.publish_level({"type": "mic_level", "level": norm_level})

            if self.vad.is_speech_active or vad_result.is_speech:
                speech_frames.append(frame)

            if vad_result.is_endpoint and speech_frames:
                break

        # 3. Transcribe speech if collected
        if speech_frames:
            self.set_state(AssistantState.TRANSCRIBING)
            audio_bytes = b"".join(speech_frames)
            try:
                transcription = self.stt.transcribe(audio_bytes).strip().lower()
                logger.info(f"Confirmation response transcription: '{transcription}'")
                if self.event_bus:
                    self.event_bus.publish({"type": "user_text", "text": transcription})

                positive_patterns = [
                    r"\byes\b", r"\byeah\b", r"\byep\b", r"\bsure\b",
                    r"\bproceed\b", r"\bconfirm\b", r"\baffirmative\b",
                    r"\bdo it\b", r"\bokay\b", r"\bok\b",
                ]
                negative_patterns = [
                    r"\bno\b", r"\bnope\b", r"\bdon't\b", r"\bcancel\b",
                    r"\bstop\b", r"\bnegative\b",
                ]

                has_positive = any(re.search(pat, transcription) for pat in positive_patterns)
                has_negative = any(re.search(pat, transcription) for pat in negative_patterns)

                if has_positive and not has_negative:
                    confirmed = True
            except Exception as e:
                logger.error(f"Error during confirmation transcription: {e}")
                confirmed = False
        else:
            logger.info("Spoken confirmation timed out with no speech detected.")
            confirmed = False

        self.set_state(prev_state)
        logger.info(f"Spoken confirmation result: {confirmed}")
        return confirmed

    def process_text_input(self, user_prompt: str, timing_tracker: dict[str, Any] | None = None) -> str:
        """
        Processes a user prompt (from voice transcription or direct text input).
        Handles memory context, intent-filtered safe tool calls, single streaming LLM execution,
        sentence-streaming TTS, and echo cooldown.

        Args:
            user_prompt: The text input from the user.
            timing_tracker: Optional dictionary tracking end-of-speech and transcript timestamps.

        Returns:
            The complete spoken/generated response text from JARVIS.
        """
        clean_prompt = user_prompt.strip()
        if not clean_prompt:
            self.set_state(AssistantState.IDLE)
            return ""

        self.set_state(AssistantState.THINKING)
        full_response_parts: list[str] = []
        t_first_sentence: float | None = None
        t_first_audio: float | None = None

        try:
            # 1. Fast Path for Unambiguous Commands (Direct execution without prior LLM call)
            fast_decision = resolve_fast_path(clean_prompt)
            if fast_decision and not fast_decision.needs_llm_summary:
                logger.info(
                    f"Fast path match for '{clean_prompt}': executing '{fast_decision.tool_name}' "
                    f"with args: {fast_decision.arguments}"
                )
                self.set_state(AssistantState.TOOL_EXECUTION)
                tool_output = self.registry.execute(
                    tool_name=fast_decision.tool_name,
                    arguments=fast_decision.arguments,
                    confirmation_handler=self.confirmation_handler,
                )
                if self.on_tool_executed:
                    try:
                        self.on_tool_executed(fast_decision.tool_name, fast_decision.arguments, tool_output)
                    except Exception as e:
                        logger.debug(f"Error in on_tool_executed callback: {e}")

                if fast_decision.response_filter:
                    final_text = filter_system_metrics(tool_output, fast_decision.response_filter)
                else:
                    final_text = tool_output

                sentence_stream = [final_text]

            elif fast_decision and fast_decision.needs_llm_summary:
                tool_to_run = fast_decision.tool_name
                logger.info(
                    f"Fast path {tool_to_run} for '{clean_prompt}': executing '{tool_to_run}' "
                    f"with args: {fast_decision.arguments}"
                )
                self.set_state(AssistantState.TOOL_EXECUTION)
                tool_output = self.registry.execute(
                    tool_name=tool_to_run,
                    arguments=fast_decision.arguments,
                    confirmation_handler=self.confirmation_handler,
                )
                if self.on_tool_executed:
                    try:
                        self.on_tool_executed(tool_to_run, fast_decision.arguments, tool_output)
                    except Exception as e:
                        logger.debug(f"Error in on_tool_executed callback: {e}")

                # One Llama call to summarize results
                messages = self.context.build_prompt_messages(clean_prompt)
                messages.append({"role": "tool", "content": tool_output})
                if tool_to_run == "get_headlines":
                    summary_prompt = (
                        f"Briefly present these news headlines for: '{clean_prompt}'. "
                        "Be concise, include the source attribution for each headline, and do not add or invent any facts."
                    )
                else:
                    summary_prompt = f"Briefly summarize the search results for: '{clean_prompt}'. Be concise and direct."

                messages.append({
                    "role": "user",
                    "content": summary_prompt,
                })
                sentence_stream = self.ollama.stream_sentences(messages=messages)

            else:
                # 2. Build conversational context with long-term memory & history
                messages = self.context.build_prompt_messages(clean_prompt)

                # 3. Intent-based tool filtering
                matching_tool_names = get_matching_tool_names(clean_prompt)
                tool_schemas = self.registry.get_tool_schemas_for_llm(tool_names=matching_tool_names) if matching_tool_names else []

                # 4. Stream from Ollama with single-call optimization
                if tool_schemas:
                    stream_iter = self.ollama.stream_chat(messages=messages, tools=tool_schemas)
                    first_event = None
                    for event in stream_iter:
                        first_event = event
                        break

                    if first_event and first_event[0] == "tool_calls":
                        # Tool call requested by model
                        tool_calls = first_event[1]
                        self.set_state(AssistantState.TOOL_EXECUTION)
                        messages.append({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": tool_calls,
                        })

                        tool_outputs: list[str] = []
                        has_summary_tool = False
                        for tc in tool_calls:
                            fn = tc.get("function", {})
                            t_name = fn.get("name", "")
                            t_args = fn.get("arguments", {})
                            if isinstance(t_args, str):
                                try:
                                    t_args = json.loads(t_args)
                                except Exception:
                                    t_args = {}

                            logger.info(f"Executing tool '{t_name}' with args: {t_args}")
                            tool_output = self.registry.execute(
                                tool_name=t_name,
                                arguments=t_args,
                                confirmation_handler=self.confirmation_handler,
                            )

                            if self.on_tool_executed:
                                try:
                                    self.on_tool_executed(t_name, t_args, tool_output)
                                except Exception as e:
                                    logger.debug(f"Error in on_tool_executed callback: {e}")

                            tool_outputs.append(tool_output)
                            if t_name in ("web_search", "get_headlines"):
                                has_summary_tool = True

                            messages.append({
                                "role": "tool",
                                "content": tool_output,
                            })

                        # Only web_search and get_headlines results go back to Llama for a summary.
                        # For every other tool, speak the tool's own output sentence directly.
                        if has_summary_tool:
                            sentence_stream = self.ollama.stream_sentences(messages=messages)
                        else:
                            sentence_stream = [out for out in tool_outputs if out.strip()]

                    elif first_event and first_event[0] == "token":
                        # Direct conversational tokens from the first streaming call (no regeneration)
                        def _token_gen():
                            yield first_event[1]
                            for next_type, next_val in stream_iter:
                                if next_type == "token":
                                    yield next_val

                        bufferer = SentenceStreamBufferer()
                        sentence_stream = bufferer.stream_sentences(_token_gen())
                    else:
                        sentence_stream = []
                else:
                    # No tool schemas attached; single streaming call
                    sentence_stream = self.ollama.stream_sentences(messages=messages)

            # 4. Stream or synthesize sentences
            if self.enable_voice_output:
                # Do NOT switch to SPEAKING yet: stay in THINKING until first audio actually plays
                audio_play_queue: queue.Queue[tuple[Path | None, str, list[float]] | None] = queue.Queue()

                def _synthesis_worker() -> None:
                    try:
                        import pythoncom
                        pythoncom.CoInitialize()
                    except Exception:
                        try:
                            import comtypes
                            comtypes.CoInitialize()
                        except Exception:
                            pass

                    try:
                        for sentence in sentence_stream:
                            if self._stop_event.is_set():
                                break

                            clean_sentence = sentence.strip()
                            if not clean_sentence:
                                continue

                            nonlocal t_first_sentence
                            if t_first_sentence is None:
                                t_first_sentence = time.perf_counter()

                            full_response_parts.append(clean_sentence)
                            if self.on_response_sentence:
                                try:
                                    self.on_response_sentence(clean_sentence)
                                except Exception as e:
                                    logger.debug(f"Error in on_response_sentence callback: {e}")

                            # Synthesize sentence in background thread
                            try:
                                audio_path = self.tts.synthesize(clean_sentence)
                                envelope: list[float] = []
                                if audio_path and Path(audio_path).is_file():
                                    try:
                                        envelope = compute_audio_envelope(audio_path, interval_ms=50)
                                    except Exception:
                                        envelope = []
                                audio_play_queue.put((audio_path, clean_sentence, envelope))
                            except Exception as e:
                                logger.warning(f"Failed to synthesize sentence '{clean_sentence}': {e}")
                    finally:
                        audio_play_queue.put(None)

                synth_thread = threading.Thread(
                    target=_synthesis_worker,
                    name="JarvisTTSSynthesizer",
                    daemon=True,
                )
                synth_thread.start()

                # Play synthesized audio chunks in order from the queue
                while not self._stop_event.is_set():
                    try:
                        item = audio_play_queue.get(timeout=0.2)
                    except queue.Empty:
                        if not synth_thread.is_alive():
                            break
                        continue

                    if item is None or self._stop_event.is_set():
                        break

                    audio_path, clean_sentence, envelope = item

                    try:
                        # Switch to SPEAKING and mute mic at the moment first audio begins playing
                        if t_first_audio is None:
                            t_first_audio = time.perf_counter()
                            self.set_state(AssistantState.SPEAKING)
                            self.capture.mute()

                        if self.event_bus:
                            if envelope:
                                self.event_bus.publish({
                                    "type": "speech_envelope",
                                    "values": envelope,
                                    "interval_ms": 50,
                                })
                            self.event_bus.publish({
                                "type": "assistant_text",
                                "text": clean_sentence,
                            })

                        if audio_path:
                            self.player.play(audio_path, blocking=True, auto_cleanup=True)
                    except Exception as e:
                        logger.warning(f"Failed to play synthesized audio '{audio_path}': {e}")

                synth_thread.join(timeout=2.0)

                # Enforce Acoustic Echo Cooldown after speech ends if audio was played
                if t_first_audio is not None:
                    self.set_state(AssistantState.COOLDOWN)
                    self.capture.unmute(cooldown_ms=self.cooldown_ms)
                    time.sleep(self.cooldown_ms / 1000.0)

            else:
                for sentence in sentence_stream:
                    clean_sentence = sentence.strip()
                    if clean_sentence:
                        if t_first_sentence is None:
                            t_first_sentence = time.perf_counter()
                        full_response_parts.append(clean_sentence)
                        if self.on_response_sentence:
                            try:
                                self.on_response_sentence(clean_sentence)
                            except Exception as e:
                                logger.debug(f"Error in on_response_sentence callback: {e}")
                        if self.event_bus:
                            self.event_bus.publish({
                                "type": "assistant_text",
                                "text": clean_sentence,
                            })

            # Timing log: one INFO line per turn with milliseconds for:
            # - end of speech to transcript
            # - transcript to first sentence
            # - first sentence to first audio
            # - Ollama prompt_eval_duration and eval_duration
            if timing_tracker and timing_tracker.get("transcript_ready_time") and t_first_sentence:
                ms_stt = timing_tracker.get("ms_stt", 0)
                ms_llm = int((t_first_sentence - timing_tracker["transcript_ready_time"]) * 1000)
                ms_tts = int((t_first_audio - t_first_sentence) * 1000) if t_first_audio else 0
                perf = getattr(self.ollama, "last_perf", {})
                p_eval_ms = perf.get("prompt_eval_ms", 0)
                eval_ms = perf.get("eval_ms", 0)
                logger.info(
                    f"[Turn Latency] End of speech to transcript: {ms_stt}ms | "
                    f"Transcript to first sentence: {ms_llm}ms | "
                    f"First sentence to first audio: {ms_tts}ms | "
                    f"Ollama prompt eval: {p_eval_ms}ms | "
                    f"Ollama eval: {eval_ms}ms"
                )

            # 5. Record conversational turns in SQLite memory
            full_response = " ".join(full_response_parts).strip()
            self.context.add_user_turn(clean_prompt)
            self.context.add_assistant_turn(full_response)

            self.set_state(AssistantState.IDLE)
            return full_response

        except Exception as e:
            logger.error(f"Error processing user request: {e}")
            self.set_state(AssistantState.ERROR)
            error_msg = "I encountered an issue processing your request. Please try again."

            if self.enable_voice_output:
                try:
                    self.capture.mute()
                    audio_path = self.tts.synthesize(error_msg)
                    self.player.play(audio_path, blocking=True, auto_cleanup=True)
                except Exception:
                    pass
                finally:
                    self.capture.unmute(cooldown_ms=self.cooldown_ms)

            self.set_state(AssistantState.IDLE)
            return error_msg
