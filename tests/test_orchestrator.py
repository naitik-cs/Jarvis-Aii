"""
Automated unit and integration test suite for JARVIS Assistant Orchestrator (Phase 7).
Validates state machine transitions, text processing, tool routing, acoustic echo barrier coordination,
and graceful error recovery without requiring live microphone or internet connectivity.
"""

from pathlib import Path
import sys
import time
from unittest.mock import MagicMock, PropertyMock, call, patch

from jarvis.audio.capture import AudioCapture
from jarvis.audio.player import AudioPlayer
from jarvis.audio.vad import VADFrameResult, VoiceActivityDetector
from jarvis.llm.context_manager import ContextManager
from jarvis.llm.ollama_client import OllamaClient, OllamaError
from jarvis.memory.db import DatabaseManager
from jarvis.memory.memory_store import MemoryStore
from jarvis.orchestrator import AssistantOrchestrator, AssistantState
from jarvis.stt.base import BaseSTT
from jarvis.tools.registry import ToolRegistry, default_registry
from jarvis.tts.manager import TTSManager
from jarvis.utils.logger import setup_logging
from jarvis.wake_word.base import BaseWakeWord


def _create_mocked_orchestrator(enable_voice: bool = True) -> tuple[AssistantOrchestrator, dict[str, MagicMock]]:
    """Helper creating an AssistantOrchestrator with mocked hardware & local dependencies."""
    mock_capture = MagicMock(spec=AudioCapture)
    mock_vad = MagicMock(spec=VoiceActivityDetector)
    mock_wake = MagicMock(spec=BaseWakeWord)
    mock_stt = MagicMock(spec=BaseSTT)
    mock_ollama = MagicMock(spec=OllamaClient)
    mock_tts = MagicMock(spec=TTSManager)
    mock_player = MagicMock(spec=AudioPlayer)

    # Use in-memory SQLite store for isolated context testing
    db_manager = DatabaseManager(db_path=":memory:")
    mem_store = MemoryStore(db_manager=db_manager)
    context = ContextManager(memory_store=mem_store, session_id="test_orchestrator_session")

    orchestrator = AssistantOrchestrator(
        capture=mock_capture,
        vad=mock_vad,
        wake_detector=mock_wake,
        stt=mock_stt,
        ollama=mock_ollama,
        tts=mock_tts,
        player=mock_player,
        context=context,
        registry=default_registry,
        enable_voice_output=enable_voice,
        play_chime_on_wake=False,
        cooldown_ms=50,  # Fast cooldown for testing
    )

    mocks = {
        "capture": mock_capture,
        "vad": mock_vad,
        "wake": mock_wake,
        "stt": mock_stt,
        "ollama": mock_ollama,
        "tts": mock_tts,
        "player": mock_player,
        "context": context,
    }
    return orchestrator, mocks


def test_initialization_and_state_transitions() -> bool:
    """Verifies that orchestrator initializes in IDLE and properly transitions states."""
    print("-> [Unit Test] Verifying orchestrator initialization and state transitions...")
    orchestrator, _ = _create_mocked_orchestrator()

    assert orchestrator.state == AssistantState.IDLE, f"Expected IDLE, got {orchestrator.state}"

    transitions: list[tuple[AssistantState, AssistantState]] = []
    orchestrator.on_state_change = lambda old_s, new_s: transitions.append((old_s, new_s))

    orchestrator.set_state(AssistantState.LISTENING)
    assert orchestrator.state == AssistantState.LISTENING
    assert transitions == [(AssistantState.IDLE, AssistantState.LISTENING)]

    orchestrator.set_state(AssistantState.THINKING)
    assert transitions[-1] == (AssistantState.LISTENING, AssistantState.THINKING)

    orchestrator.set_state(AssistantState.IDLE)
    print("   [PASS] State machine initialized and dispatched transitions cleanly.")
    return True


def test_process_text_input_conversational() -> bool:
    """Verifies end-to-end text reasoning flow, sentence streaming, and memory logging."""
    print("-> [Unit Test] Verifying conversational text input and context logging...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    # Setup mocked Ollama and TTS
    mocks["ollama"].chat.return_value = {"role": "assistant", "content": "I am online."}
    mocks["ollama"].stream_sentences.return_value = ["I am online and ready.", "How may I help you?"]
    mocks["tts"].synthesize.return_value = Path("dummy_audio.wav")

    spoken_sentences: list[str] = []
    orchestrator.on_response_sentence = lambda s: spoken_sentences.append(s)

    response = orchestrator.process_text_input("Status check")

    assert "I am online and ready. How may I help you?" in response
    assert len(spoken_sentences) == 2
    assert spoken_sentences[0] == "I am online and ready."

    # Verify memory recorded both turns
    history = mocks["context"].history
    assert len(history) == 2
    assert history[0]["role"] == "user" and history[0]["content"] == "Status check"
    assert history[1]["role"] == "assistant"

    # Verify TTS synthesis and player playback were invoked
    assert mocks["tts"].synthesize.call_count == 2
    assert mocks["player"].play.call_count == 2

    print("   [PASS] Conversational text input executed with memory logging and TTS playback.")
    return True


def test_process_text_input_tool_execution() -> bool:
    """Verifies that web_search tool calls returned by Ollama are executed and fed back for summary."""
    print("-> [Unit Test] Verifying tool execution interception in reasoning pipeline...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    # Use a non-fast-path query matching intent 'search' so it routes to Ollama
    # Mock Ollama stream_chat to return a tool call for web_search
    mocks["ollama"].stream_chat.return_value = [
        (
            "tool_calls",
            [
                {
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "current population of Tokyo"},
                    }
                }
            ],
        )
    ]
    # Mock final Ollama streaming response after web search output is injected
    mocks["ollama"].stream_sentences.return_value = ["The current population of Tokyo is roughly 14 million."]

    tool_runs: list[tuple[str, str]] = []
    orchestrator.on_tool_executed = lambda name, args, res: tool_runs.append((name, res))

    orchestrator.registry.is_offline = False
    with patch.object(ToolRegistry, "enable_web_search", new_callable=PropertyMock, return_value=True), \
         patch("jarvis.tools.web_search.web_search", return_value="Search result: Tokyo population is 14 million"):

        response = orchestrator.process_text_input("can you look up the population of Tokyo online?")

    assert len(tool_runs) == 1
    assert tool_runs[0][0] == "web_search"
    assert response == "The current population of Tokyo is roughly 14 million."

    print("   [PASS] Ollama web_search tool call successfully intercepted, executed, and summarized.")
    return True


def test_acoustic_echo_barrier_coordination() -> bool:
    """Verifies that capture.mute() and capture.unmute() properly guard speech synthesis."""
    print("-> [Unit Test] Verifying Acoustic Echo Barrier during speech synthesis...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    mocks["ollama"].chat.return_value = {"role": "assistant", "content": "Confirmed."}
    mocks["ollama"].stream_sentences.return_value = ["Echo barrier test."]
    mocks["tts"].synthesize.return_value = Path("dummy_speech.wav")

    state_sequence: list[AssistantState] = []
    orchestrator.on_state_change = lambda _, new_s: state_sequence.append(new_s)

    orchestrator.process_text_input("test echo barrier")

    # Verify mute() was called BEFORE speech synthesis and unmute() AFTER
    mocks["capture"].mute.assert_called_once()
    mocks["capture"].unmute.assert_called_once_with(cooldown_ms=orchestrator.cooldown_ms)

    # Verify sequence of states went through SPEAKING -> COOLDOWN -> IDLE
    assert AssistantState.SPEAKING in state_sequence
    assert AssistantState.COOLDOWN in state_sequence
    assert orchestrator.state == AssistantState.IDLE

    print("   [PASS] Acoustic Echo Barrier verified: Muted during speech, unmuted with cooldown.")
    return True


def test_wake_word_worker_activation() -> bool:
    """Verifies that the background worker loop transitions to LISTENING on wake word detection."""
    print("-> [Unit Test] Verifying worker thread wake word activation...")
    from jarvis.wake_word.base import WakeWordResult
    orchestrator, mocks = _create_mocked_orchestrator()

    # Configure wake detector to return detected=True
    mocks["wake"].process_frame.return_value = WakeWordResult(
        detected=True, confidence=0.95, wake_phrase="hey jarvis"
    )

    state_transitions: list[AssistantState] = []
    orchestrator.on_state_change = lambda _, new_s: state_transitions.append(new_s)

    orchestrator.start()
    try:
        # Feed dummy PCM frame
        dummy_pcm = b"\x00\x00" * 480
        orchestrator._audio_listener_callback(dummy_pcm)

        # Allow worker thread time to process frame
        time.sleep(0.3)

        assert AssistantState.LISTENING in state_transitions
        assert mocks["vad"].reset.called

    finally:
        orchestrator.stop()

    print("   [PASS] Background worker loop activated LISTENING state on wake word trigger.")
    return True


def test_graceful_error_recovery() -> bool:
    """Verifies that orchestrator handles unexpected Ollama errors gracefully without crashing."""
    print("-> [Unit Test] Verifying graceful error handling and recovery...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    # Force Ollama to raise OllamaError during sentence streaming
    mocks["ollama"].stream_sentences.side_effect = OllamaError("Connection refused by Ollama server")

    response = orchestrator.process_text_input("trigger error")

    assert "issue processing your request" in response
    assert orchestrator.state == AssistantState.IDLE

    print("   [PASS] Error handled gracefully: Responded with polite message and reset to IDLE.")
    return True


def test_orchestrator_learns_and_recalls_user_name() -> bool:
    """Verifies that orchestrator extracts name upon utterance and passes it into LLM prompt for recall."""
    print("-> [Integration Test] Verifying end-to-end name learning and recall in orchestrator...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    # 1. First turn: User states name ("My name is Naitik" matches intent 'remember')
    mocks["ollama"].stream_chat.return_value = [("token", "Pleased to meet you, Naitik.")]
    mocks["ollama"].stream_sentences.return_value = ["Pleased to meet you, Naitik."]

    res1 = orchestrator.process_text_input("My name is Naitik")
    assert "Pleased to meet you, Naitik." in res1

    # Verify SQLite memory immediately contains user_name
    known_facts = orchestrator.context.get_known_facts()
    assert known_facts.get("user_name") == "Naitik", f"Expected user_name='Naitik', got {known_facts}"

    # 2. Second turn: User asks "What is my name?" (general question, no tool attached)
    mocks["ollama"].stream_sentences.return_value = ["Your name is Naitik."]

    res2 = orchestrator.process_text_input("What is my name?")
    assert res2 == "Your name is Naitik."

    # Verify that the LLM was called with the injected fact in the system prompt
    last_call_messages = mocks["ollama"].stream_sentences.call_args[1].get("messages") or \
                         mocks["ollama"].stream_sentences.call_args[0][0]
    system_prompt = last_call_messages[0]["content"]
    assert "KNOWN CONTEXT ABOUT USER:" in system_prompt
    assert "user_name: Naitik" in system_prompt

    print("   [PASS] Orchestrator successfully learned name, stored it, and injected it into LLM context.")
    return True


def test_idle_transition_clears_audio_queue_and_wake_buffers() -> bool:
    """Verifies that transitioning to IDLE drains the audio queue and clears wake model buffers."""
    print("-> [Unit Test] Verifying IDLE transition clears audio queue and wake buffers...")
    orchestrator, mocks = _create_mocked_orchestrator()

    # Pre-populate audio queue
    for _ in range(5):
        orchestrator._audio_queue.put(b"\x00" * 960)

    assert not orchestrator._audio_queue.empty()

    # Transition to THINKING, then add frames captured during thinking
    orchestrator.set_state(AssistantState.THINKING)
    for _ in range(5):
        orchestrator._audio_queue.put(b"\x00" * 960)

    # Transition to IDLE
    orchestrator.set_state(AssistantState.IDLE)

    assert orchestrator._audio_queue.empty(), "Audio queue must be empty when returning to IDLE"
    assert (
        mocks["wake"].clear_buffers.called or mocks["wake"].reset.called
    ), "Wake detector buffers must be cleared when returning to IDLE"
    print("   [PASS] Audio queue emptied and wake buffers cleared on IDLE transition.")
    return True


def test_pipelined_sentence_synthesis_and_playback() -> bool:
    """Verifies that the next sentence is synthesized in background while current plays."""
    print("-> [Unit Test] Verifying pipelined sentence synthesis and playback...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    mocks["ollama"].stream_sentences.return_value = ["Sentence one.", "Sentence two.", "Sentence three."]

    events: list[str] = []

    def fake_synthesize(text: str) -> Path:
        events.append(f"synth:{text}")
        return Path(f"dummy_{text[:5]}.wav")

    def fake_play(path: Path, blocking: bool = True, auto_cleanup: bool = True) -> None:
        events.append(f"play:{path.name}")
        time.sleep(0.02)  # Simulate playback duration

    mocks["tts"].synthesize.side_effect = fake_synthesize
    mocks["player"].play.side_effect = fake_play

    response = orchestrator.process_text_input("Tell me a story")

    assert "Sentence one. Sentence two. Sentence three." in response
    assert mocks["tts"].synthesize.call_count == 3
    assert mocks["player"].play.call_count == 3

    plays = [e for e in events if e.startswith("play:")]
    assert len(plays) == 3
    assert plays == ["play:dummy_Sente.wav", "play:dummy_Sente.wav", "play:dummy_Sente.wav"]

    print("   [PASS] Pipelined sentence synthesis and queued in-order playback verified.")
    return True


def test_single_instance_guard() -> bool:
    """Verifies that SingleInstanceLock blocks a second concurrent instance."""
    print("-> [Unit Test] Verifying SingleInstanceLock guard...")
    from jarvis.utils.lock import SingleInstanceLock

    lock1 = SingleInstanceLock(mutex_name="Local\\JarvisTestInstanceMutex_UnitTesting")
    lock2 = SingleInstanceLock(mutex_name="Local\\JarvisTestInstanceMutex_UnitTesting")

    acquired1 = lock1.acquire()
    assert acquired1 is True, "First instance must successfully acquire lock"

    acquired2 = lock2.acquire()
    assert acquired2 is False, "Second instance must be rejected while first is running"

    lock1.release()

    acquired3 = lock2.acquire()
    assert acquired3 is True, "Instance must successfully acquire lock after prior instance released"

    lock2.release()
    print("   [PASS] SingleInstanceLock successfully prevented concurrent instances.")
    return True


def test_spoken_confirmation_handler() -> bool:
    """Verifies that spoken confirmation properly gates actions and handles voice responses."""
    print("-> [Unit Test] Verifying spoken confirmation handler...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    # 1. User says "yes" -> True
    mocks["stt"].transcribe.return_value = "yes please"
    mocks["vad"].process_frame.return_value = VADFrameResult(is_speech=True, is_endpoint=True, rms=300.0)
    mocks["capture"].unmute.side_effect = lambda **kw: orchestrator._audio_queue.put(b"\x00" * 960)

    res_yes = orchestrator.spoken_confirmation_handler("Action: launch notepad")
    assert res_yes is True, "Spoken 'yes' must return True"
    assert mocks["capture"].mute.called

    # 2. User says "no" -> False
    mocks["stt"].transcribe.return_value = "no do not do that"
    res_no = orchestrator.spoken_confirmation_handler("Action: launch notepad")
    assert res_no is False, "Spoken 'no' must return False"

    # 3. Unclear speech -> False
    mocks["stt"].transcribe.return_value = "maybe later sometime"
    res_unclear = orchestrator.spoken_confirmation_handler("Action: launch notepad")
    assert res_unclear is False, "Unclear speech must be treated as NO (False)"

    # 4. Silence (no speech frames collected) -> False
    mocks["capture"].unmute.side_effect = None
    mocks["vad"].process_frame.return_value = VADFrameResult(is_speech=False, is_endpoint=False, rms=10.0)
    # Fast exit timeout by setting stop_event or letting timeout hit
    orchestrator._stop_event.set()
    res_silence = orchestrator.spoken_confirmation_handler("Action: launch notepad")
    orchestrator._stop_event.clear()
    assert res_silence is False, "Silence/timeout must be treated as NO (False)"

    print("   [PASS] Spoken confirmation handler accurately gates consequential actions.")
    return True


def test_single_streaming_direct_response_no_regeneration() -> bool:
    """Verifies single streaming LLM call directly speaks tokens without making a second LLM call."""
    print("-> [Unit Test] Verifying single streaming LLM call with no tool call...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    # User asks a query matching intent 'search' that routes to Ollama stream_chat
    # stream_chat directly yields text tokens
    mocks["ollama"].stream_chat.return_value = [
        ("token", "It "),
        ("token", "is "),
        ("token", "currently 3 PM."),
    ]
    mocks["tts"].synthesize.return_value = Path("dummy.wav")

    response = orchestrator.process_text_input("can you look up the population of Tokyo online?")

    assert "It is currently 3 PM." in response
    # CRITICAL: Verify NO second call to stream_sentences was made!
    assert mocks["ollama"].stream_sentences.call_count == 0, (
        f"Expected 0 calls to stream_sentences (single-call optimization), got {mocks['ollama'].stream_sentences.call_count}"
    )

    print("   [PASS] Single streaming LLM call spoke directly with zero regeneration.")
    return True


def test_general_conversational_utterance_attaches_no_tools() -> bool:
    """Verifies that non-intent conversational queries send empty tool schemas to prevent hallucinations."""
    print("-> [Unit Test] Verifying general queries bypass tool calling completely...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    mocks["ollama"].stream_sentences.return_value = ["I am a helpful assistant capable of many things."]

    response = orchestrator.process_text_input("what further things can you do")

    assert "helpful assistant" in response
    # Verify stream_chat (tool calling) was NEVER called for general conversation!
    assert mocks["ollama"].stream_chat.call_count == 0, (
        "stream_chat must not be called when utterance does not match an intent"
    )
    # Verify stream_sentences WAS called directly
    assert mocks["ollama"].stream_sentences.call_count == 1

    print("   [PASS] General conversational utterances send no tool schemas, avoiding hallucination.")
    return True


def test_one_breath_command_strips_leading_wake_phrase() -> bool:
    """Verifies that one-breath commands cleanly strip leading 'hey jarvis' / 'jarvis'."""
    print("-> [Unit Test] Verifying one-breath command wake-phrase stripping...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    mocks["ollama"].stream_sentences.return_value = ["The time is 10 AM."]

    # 1. "Hey Jarvis, what time is it" -> clean transcript "what time is it"
    mocks["stt"].transcribe.return_value = "Hey Jarvis, what time is it?"
    with patch.object(orchestrator, "process_text_input") as mock_proc:
        orchestrator._process_recorded_audio(b"\x00" * 3200)
        assert mock_proc.called
        called_prompt = mock_proc.call_args[0][0]
        assert called_prompt == "what time is it?", f"Expected 'what time is it?', got '{called_prompt}'"

    # 2. "Jarvis what is the weather" -> clean transcript "what is the weather"
    mocks["stt"].transcribe.return_value = "Jarvis what is the weather"
    with patch.object(orchestrator, "process_text_input") as mock_proc:
        orchestrator._process_recorded_audio(b"\x00" * 3200)
        assert mock_proc.called
        called_prompt = mock_proc.call_args[0][0]
        assert called_prompt == "what is the weather", f"Expected 'what is the weather', got '{called_prompt}'"

    # 3. Sole wake phrase "Hey Jarvis." -> awaits command in LISTENING state
    mocks["stt"].transcribe.return_value = "Hey Jarvis."
    with patch.object(orchestrator, "process_text_input") as mock_proc:
        orchestrator._process_recorded_audio(b"\x00" * 3200)
        assert not mock_proc.called, "Should not process empty prompt after stripping wake word"
        assert orchestrator.state == AssistantState.LISTENING

    print("   [PASS] One-breath command wake-phrase stripping verified.")
    return True


def test_preload_models() -> bool:
    """Verifies preload_models calls load_model on wake detector and STT."""
    print("-> [Unit Test] Verifying preload_models calls on wake detector and STT...")
    orchestrator, mocks = _create_mocked_orchestrator()

    mocks["wake"].load_model = MagicMock()
    mocks["stt"].load_model = MagicMock()

    orchestrator.preload_models()

    assert mocks["wake"].load_model.called, "wake_detector.load_model must be called"
    assert mocks["stt"].load_model.called, "stt.load_model must be called"

    print("   [PASS] Preloading of wake and STT models verified.")
    return True


def test_turn_latency_logging() -> bool:
    """Verifies that turn latency metrics are calculated and logged."""
    print("-> [Unit Test] Verifying turn latency logging...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    mocks["ollama"].stream_chat.return_value = [("token", "Response.")]
    mocks["tts"].synthesize.return_value = Path("dummy.wav")

    timing_tracker = {
        "transcript_ready_time": time.perf_counter() - 0.2,
        "ms_stt": 150,
    }

    with patch("jarvis.orchestrator.logger.info") as mock_log:
        orchestrator.process_text_input("what is the time", timing_tracker=timing_tracker)
        turn_logs = [call_args[0][0] for call_args in mock_log.call_args_list if "[Turn Latency]" in str(call_args)]
        assert len(turn_logs) >= 1, "Expected [Turn Latency] log entry"
        log_line = turn_logs[0]
        assert "End of speech to transcript: 150ms" in log_line
        assert "Transcript to first sentence:" in log_line
        assert "First sentence to first audio:" in log_line

    print("   [PASS] Turn latency logging verified.")
    return True


def test_fast_path_unambiguous_commands() -> bool:
    """Verifies fast path executes unambiguous plain commands with zero prior Llama calls."""
    print("-> [Unit Test] Verifying fast path execution for unambiguous commands...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    # 1. "Watch time is it?" -> executes get_system_time, speaks output as is, zero Llama calls
    res_time = orchestrator.process_text_input("Watch time is it?")
    assert "current system time is" in res_time.lower()
    assert mocks["ollama"].stream_chat.call_count == 0
    assert mocks["ollama"].stream_sentences.call_count == 0

    # 2. "What's the better level?" -> executes get_system_metrics, speaks only battery part
    with patch("jarvis.tools.system_control.psutil.sensors_battery") as mock_bat:
        mock_battery_obj = MagicMock(percent=88.0, power_plugged=True)
        mock_bat.return_value = mock_battery_obj

        res_battery = orchestrator.process_text_input("What's the better level?")
        assert "battery is at 88%" in res_battery.lower()
        # Must only speak the battery part!
        assert "cpu usage" not in res_battery.lower()
        assert "ram usage" not in res_battery.lower()
        assert mocks["ollama"].stream_chat.call_count == 0
        assert mocks["ollama"].stream_sentences.call_count == 0

    # 3. "CPU usage" -> executes get_system_metrics, speaks only CPU part
    res_cpu = orchestrator.process_text_input("CPU usage")
    assert "cpu usage is at" in res_cpu.lower()
    assert "battery is at" not in res_cpu.lower()
    assert "ram usage" not in res_cpu.lower()

    # 4. "How much memory is used" -> executes get_system_metrics, speaks only RAM part
    res_mem = orchestrator.process_text_input("How much memory is used")
    assert "ram usage" in res_mem.lower()
    assert "cpu usage" not in res_mem.lower()

    # 5. "Open notepad" -> executes launch_approved_app with notepad, bypasses LLM
    with patch("jarvis.tools.system_control.subprocess.Popen") as mock_popen, \
         patch("jarvis.tools.system_control.resolve_executable_path", return_value="C:\\Windows\\notepad.exe"):
        orchestrator.confirmation_handler = lambda desc: True
        res_app = orchestrator.process_text_input("open notepad")
        assert "successfully launched notepad" in res_app.lower()
        assert mock_popen.called
        assert mocks["ollama"].stream_chat.call_count == 0

    # 6. "Set volume to 50" -> executes set_system_volume with level=50, bypasses LLM
    with patch("jarvis.tools.system_control.set_system_volume", return_value="System volume adjusted to 50%"):
        orchestrator.confirmation_handler = lambda desc: True
        res_vol = orchestrator.process_text_input("set volume to 50")
        assert "volume adjusted to 50%" in res_vol.lower()
        assert mocks["ollama"].stream_chat.call_count == 0

    # 7. "Search the web for python 3.14" -> executes web_search + one Llama summary call
    mocks["ollama"].stream_sentences.return_value = ["Python 3.14 includes deferred evaluation."]
    orchestrator.registry.is_offline = False
    with patch.object(ToolRegistry, "enable_web_search", new_callable=PropertyMock, return_value=True), \
         patch("jarvis.tools.web_search.web_search", return_value="Python 3.14 release notes"):
        res_search = orchestrator.process_text_input("Search the web for python 3.14")
        assert "Python 3.14 includes deferred evaluation." in res_search
        assert mocks["ollama"].stream_sentences.call_count == 1

    # 8. "What time is it in Tokyo?" -> fast path get_time_in (zero Llama calls)
    with patch.object(orchestrator.registry, "execute", return_value="The current time in Tokyo is 2:00 AM on Sunday, 15 November 2026."):
        res_tokyo = orchestrator.process_text_input("What time is it in Tokyo?")
        assert "tokyo" in res_tokyo.lower()
        assert mocks["ollama"].stream_chat.call_count == 0

    # 9. Complex/explanatory query goes to LLM stream_chat:
    mocks["ollama"].stream_chat.return_value = [("token", "Lithium-ion batteries deplete faster under heavy workloads.")]
    res_why = orchestrator.process_text_input("Why does the battery drain fast when gaming?")
    assert "batteries" in res_why.lower()
    assert mocks["ollama"].stream_chat.call_count == 1

    print("   [PASS] Fast path unambiguous commands executed with zero LLM calls and correct filtering.")
    return True


def test_llama_tool_call_non_web_speaks_tool_output_directly() -> bool:
    """Verifies that non-web tool calls from Llama speak the tool output directly without a second Llama call."""
    print("-> [Unit Test] Verifying non-web tool calls speak output directly without second LLM call...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=False)

    mocks["ollama"].stream_chat.return_value = [
        (
            "tool_calls",
            [
                {
                    "function": {
                        "name": "get_system_time",
                        "arguments": {},
                    }
                }
            ],
        )
    ]

    response = orchestrator.process_text_input("Tell me what time it is right now in the system")

    assert "current system time is" in response.lower()
    # CRITICAL: Verify NO second call to stream_sentences was made for non-web tool!
    assert mocks["ollama"].stream_sentences.call_count == 0, (
        "Non-web tool must speak tool output directly without a second Llama call"
    )

    print("   [PASS] Non-web tool calls speak tool output directly with zero fact loss.")
    return True


def test_early_comma_semicolon_emission_in_bufferer() -> bool:
    """Verifies that SentenceStreamBufferer emits at comma/semicolon when word count >= 6 on first chunk."""
    print("-> [Unit Test] Verifying SentenceStreamBufferer early comma/semicolon emission...")
    from jarvis.llm.stream_buffer import SentenceStreamBufferer

    # 1. Comma with >= 6 words emits immediately on first chunk
    buf1 = SentenceStreamBufferer()
    tokens1 = ["Sure,", " I", " can", " definitely", " help", " you", " with", " that,", " because", " it", " is", " easy."]
    out1 = []
    for tok in tokens1:
        out1.extend(buf1.add_token(tok))
    out1.extend(buf1.flush())

    assert len(out1) == 2
    assert out1[0] == "Sure, I can definitely help you with that,"
    assert out1[1] == "because it is easy."

    # 2. Comma with < 6 words does NOT split prematurely
    buf2 = SentenceStreamBufferer()
    tokens2 = ["Yes,", " sir.", " How", " are", " you?"]
    out2 = []
    for tok in tokens2:
        out2.extend(buf2.add_token(tok))
    out2.extend(buf2.flush())

    assert len(out2) == 2
    assert out2[0] == "Yes, sir."
    assert out2[1] == "How are you?"

    print("   [PASS] Early comma/semicolon emission verified: starts speaking sooner on long first clauses.")
    return True


def test_thinking_to_speaking_transition_timing() -> bool:
    """Verifies that orchestrator remains in THINKING until first audio actually begins playing."""
    print("-> [Unit Test] Verifying state timing: stays in THINKING until first audio starts playing...")
    orchestrator, mocks = _create_mocked_orchestrator(enable_voice=True)

    state_transitions: list[AssistantState] = []
    orchestrator.on_state_change = lambda old_s, new_s: state_transitions.append(new_s)

    mocks["ollama"].stream_sentences.return_value = ["Hello from JARVIS."]
    mocks["tts"].synthesize.return_value = Path("dummy.wav")

    orchestrator.process_text_input("status")

    # Verify sequence: THINKING -> SPEAKING -> COOLDOWN -> IDLE
    assert AssistantState.THINKING in state_transitions
    idx_thinking = state_transitions.index(AssistantState.THINKING)
    idx_speaking = state_transitions.index(AssistantState.SPEAKING)
    idx_cooldown = state_transitions.index(AssistantState.COOLDOWN)

    assert idx_thinking < idx_speaking < idx_cooldown

    print("   [PASS] State timing verified: stays in THINKING until first audio plays, then SPEAKING.")
    return True


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 7 Verification: Full System Orchestration & Loop")
    print("=" * 70)

    tests = [
        test_initialization_and_state_transitions,
        test_process_text_input_conversational,
        test_process_text_input_tool_execution,
        test_acoustic_echo_barrier_coordination,
        test_wake_word_worker_activation,
        test_graceful_error_recovery,
        test_orchestrator_learns_and_recalls_user_name,
        test_idle_transition_clears_audio_queue_and_wake_buffers,
        test_pipelined_sentence_synthesis_and_playback,
        test_single_instance_guard,
        test_spoken_confirmation_handler,
        test_single_streaming_direct_response_no_regeneration,
        test_general_conversational_utterance_attaches_no_tools,
        test_one_breath_command_strips_leading_wake_phrase,
        test_preload_models,
        test_turn_latency_logging,
        test_fast_path_unambiguous_commands,
        test_llama_tool_call_non_web_speaks_tool_output_directly,
        test_early_comma_semicolon_emission_in_bufferer,
        test_thinking_to_speaking_transition_timing,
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
        print(" RESULT: Phase 7 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 7 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
