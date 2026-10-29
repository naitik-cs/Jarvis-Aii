# JARVIS AI Assistant - Phased Implementation Plan

## 1. Overview & Guiding Principles

This implementation plan adheres strictly to our incremental development workflow:
1. **Small, Ordered Phases**: Build from core foundation outward (Environment & Config -> Brain -> Speech Output -> Speech Input -> Wake Word -> Memory -> Safe Tools -> System Integration).
2. **Testing After Each Phase**: Every phase has standalone verification scripts and automated tests before moving forward.
3. **Git Commit After Each Phase**: Clean, isolated commits representing verifiable checkpoints.
4. **Strict Scope Control**: No premature dependency installation or feature creep; Phase 0 focuses solely on environment foundation.
5. **Safety & Zero-Cost**: Utilize free, local, or open-source tools with zero paid API requirements and hard application-level safety controls.

---

## 2. Technology Selection & Python 3.14 Compatibility Matrix

| Component | Selected Technology | Offline / Online | PyPI Wheel Status (Python 3.14 Windows x64) | Rationale & Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **LLM Runtime** | **Ollama** (`llama3.2:latest`) | **100% Offline** | Standalone Windows Service | Pre-installed, 2.0 GB, ~3B parameters. Zero Python dependency conflicts. |
| **LLM Client** | `httpx` | **100% Offline** (localhost) | `py3-none-any` wheel available | Pure Python asynchronous/synchronous HTTP client. |
| **TTS (Offline)** | `pyttsx3` (Windows SAPI5) | **100% Offline** | `py3-none-any` wheel available | Zero internet requirement, built-in Windows voice engine (`win32com`). |
| **TTS (Online)** | `edge-tts` (Neural Voices) | **Online (HTTPS)** | `py3-none-any` wheel available | Optional high-quality natural voice. Streams audio from Microsoft public endpoints. |
| **Audio Capture** | `sounddevice` | **100% Offline** | `py3-none-any` wheel (Bundled PortAudio DLL) | Eliminates compilation errors. (`pyaudio` is **disqualified** due to missing cp314 wheels). |
| **VAD** | Energy/RMS + `webrtcvad-wheels` | **100% Offline** | `cp314-win_amd64` wheel available | Lightweight silence/endpoint detection. RMS fallback requires pure NumPy. |
| **STT Engine** | `faster-whisper` (`tiny.en`/`base.en`)| **100% Offline** | `cp314-win_amd64` wheels (`ctranslate2`, `onnxruntime`, `av`, `tokenizers`) | 4x faster CPU transcription, ~300-500 MB RAM. Fallback: `vosk` or `whisper.cpp`. |
| **Wake Word** | `openWakeWord` or `vosk` | **100% Offline** | `onnxruntime` has `cp314-win_amd64`; Vosk has `py3-none-win_amd64` | Local inference in RAM circular buffer (~1-3% CPU). |
| **Persistent Memory**| `sqlite3` | **100% Offline** | Python Standard Library | Built-in, zero external dependencies, robust transactional queries. |
| **Web Search** | `duckduckgo-search` | **Online (HTTPS)** | `py3-none-any` wheel available | Optional, keyless internet search for real-time information. |
| **Configuration** | `python-dotenv` | **100% Offline** | `py3-none-any` wheel available | Pure Python environment variable parser. |

### Python 3.14 Uncertainty & Virtual Environment Fallback Plan
- While our PyPI inspection confirms that modern wheels exist for `sounddevice`, `ctranslate2`, `onnxruntime`, `tokenizers`, and `av`, Python 3.14 is a bleeding-edge release.
- **Fallback Rule**: If deep C-extension runtime errors (e.g., C runtime DLL conflicts) emerge during Phase 2 or Phase 3, we will propose establishing a separate **Python 3.12 or 3.13** virtual environment as a stable fallback.
- **Strict Constraint**: The installed Python version and current environment will not be modified without explicit user approval.

---

## 3. Operational Profiles

The assistant supports two well-defined operating profiles:
1. **Full Offline Profile (Zero Network Egress)**:
   - LLM: Local Ollama (`llama3.2:latest`)
   - STT: Local Faster-Whisper (`tiny.en` on CPU)
   - TTS: Local Windows SAPI5 (`pyttsx3`)
   - Memory: Local SQLite (`data/jarvis.db`)
   - Tools: Local Read-Only & Consequential Tools (Time, Metrics, Volume, Approved Apps)
   - Internet connection required: **None**
2. **Hybrid Online Profile (Enhanced Speech & Search)**:
   - Full Offline Profile + Microsoft Edge Neural TTS + DuckDuckGo Web Search.
   - Internet connection required: **Yes (HTTPS for Edge TTS and DuckDuckGo)**
   - Notice: We do **not** claim full offline operation when Hybrid Mode is enabled, but user prompts and full context history remain strictly local to Ollama.

---

## 4. Phased Roadmap

```
+------------------------------------------------------------------------------------+
|  Phase 0: Environment Verification, Git Initialization, Config & Logging           |
|           (STRICT: No application dependencies installed, no features implemented) |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 1: Ollama Llama 3.2 Client, System Prompts & Streaming Sentence Buffer     |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 2: Speech Synthesis (TTS) - Dual Engine (Offline SAPI5 + Optional Edge-TTS) |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 3: Audio Ingestion, VAD, Echo Barrier & Local STT (Faster-Whisper / Vosk)   |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 4: Wake Word Detection Pipeline ("Hey Jarvis" with Cooldown Protection)     |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 5: Persistent SQLite Memory & Context Window Management                     |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 6: Safe Tool Integration (Strict Allowlist, Code Gatekeeper, DDG Search)   |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|  Phase 7: Full System Orchestration & Interactive Voice Loop                       |
+------------------------------------------------------------------------------------+
```

---

## 5. Detailed Phase Specifications

### Phase 0: Project Setup, Git Init, Config & Logging
- **Strict Scope Boundaries**:
  - Restrict Phase 0 to repository initialization, `.gitignore`, safe configuration templates, logging, and environment verification.
  - **Do NOT install application dependencies** or implement features in Phase 0.
  - Ensure `.env` is excluded from Git and `.env.example` contains placeholders only.
  - Do NOT overwrite existing files.
  - Do NOT stage or commit unrelated user files.
- **Tasks**:
  1. Initialize Git repository (`git init`).
  2. Create comprehensive `.gitignore` (ignoring `.venv/`, `__pycache__/`, `*.db`, `audio_cache/`, `.env`, `data/logs/`).
  3. Create `.env.example` with safe placeholder configuration keys (no secrets).
  4. Create `config.py` using standard library / pure-Python configuration loader.
  5. Implement modular structured logging in `jarvis/utils/logger.py` (Console + Rotating File in `data/logs/`).
  6. Create an environment verification script `verify_env.py` checking:
     - Python runtime version (3.14.2)
     - Virtual environment status
     - Ollama service accessibility (`http://localhost:11434/api/tags`) and model readiness (`llama3.2:latest`)
     - Windows audio device readiness (without installing new packages)
- **Dependencies**: Standard library only (no pip installs).
- **Exact Verification Criteria**:
  - `git status` shows clean tracking with `.venv` and `.env` properly ignored.
  - Run `python verify_env.py` -> Reports PASS for Python version, virtualenv, Ollama connectivity, and Llama 3.2 availability.
  - Run `python -m jarvis.utils.logger` -> Verifies log lines write to console and `data/logs/jarvis.log`.
- **Commit**: `build: initialize repository, gitignore, configuration template, and logging`

---

### Phase 1: Ollama Llama 3.2 Client & Prompt Engine
- **Objective**: Establish low-latency streaming communication with the local Ollama instance running `llama3.2:latest`.
- **Tasks**:
  1. Install `httpx` in virtual environment.
  2. Implement `OllamaClient` in `jarvis/llm/ollama_client.py` using streaming HTTP calls.
  3. Implement voice-optimized system prompts in `jarvis/llm/prompts.py` (concise spoken English, no raw markdown).
  4. Implement `SentenceStreamBufferer` in `jarvis/llm/stream_buffer.py` to chunk incoming tokens into complete sentences.
  5. Build CLI test script `tests/test_ollama.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_ollama`.
  - Validate streamed token response from local `llama3.2:latest` with initial sentence chunk emitted in < 1.2s.
- **Commit**: `feat(llm): implement Ollama client and streaming sentence buffer for Llama 3.2`

---

### Phase 2: Speech Synthesis (TTS) - Dual Engine
- **Objective**: Implement voice output with 100% offline SAPI5 and optional online Edge-TTS.
- **Tasks**:
  1. Define `BaseTTS` interface in `jarvis/tts/base.py`.
  2. Implement `Pyttsx3Engine` in `jarvis/tts/pyttsx3_engine.py` (Windows SAPI5 offline default).
  3. Implement `EdgeTTSEngine` in `jarvis/tts/edge_tts_engine.py` (Optional online high-quality neural voice).
  4. Implement `AudioPlayer` in `jarvis/audio/player.py` for non-blocking playback with completion callbacks.
  5. Build test harness `tests/test_tts.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_tts --engine pyttsx3` (verifies audible 100% offline speech output).
  - Run `python -m tests.test_tts --engine edge` (verifies audible neural speech output over internet).
  - Simulate offline network; verify automated fallback to SAPI5 without exceptions.
- **Commit**: `feat(tts): add dual-engine speech synthesis with offline SAPI5 and online Edge-TTS`

---

### Phase 3: Microphone Audio Ingestion, VAD & Local STT
- **Objective**: Capture microphone audio safely, detect speech boundaries, and transcribe speech locally.
- **Tasks**:
  1. Implement `AudioCapture` in `jarvis/audio/capture.py` using `sounddevice` with RAM circular buffer (no disk persistence).
  2. Implement `VoiceActivityDetector` in `jarvis/audio/vad.py` (silence detection / endpointing).
  3. Define `BaseSTT` interface in `jarvis/stt/base.py`.
  4. Implement `FasterWhisperEngine` in `jarvis/stt/whisper_engine.py` (`tiny.en` or `base.en`). Fallback: `VoskEngine`.
  5. Implement **Acoustic Echo Barrier**: Add `mute()` and `unmute(cooldown_ms=400)` methods to `AudioCapture` to prevent self-transcription.
  6. Build test script `tests/test_stt.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_stt`.
  - Speak into the microphone; verify VAD marks speech end and outputs accurate text transcription locally.
  - Verify muting stops microphone buffer accumulation during simulated playback.
- **Commit**: `feat(stt): implement sounddevice capture, VAD, echo barrier, and local STT`

---

### Phase 4: Wake Word Detection Pipeline
- **Objective**: Continuously listen for "Hey Jarvis" in background RAM buffer and trigger activation.
- **Tasks**:
  1. Define `BaseWakeWord` interface in `jarvis/wake_word/base.py`.
  2. Implement `openWakeWord` / `vosk` detector in `jarvis/wake_word/detector.py`.
  3. Configure confidence threshold (0.70+) and 2.0s refractory lockout against false activations.
  4. Add gentle activation chime playback.
  5. Build test script `tests/test_wake_word.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_wake_word`.
  - Speak random conversational words (must remain idle).
  - Say *"Hey Jarvis"* -> triggers activation chime and switches state to `LISTENING`.
- **Commit**: `feat(wake): implement local wake word detection with false-trigger suppression`

---

### Phase 5: Persistent Memory Store & Context Management
- **Objective**: Store conversation history and user preferences locally in SQLite.
- **Tasks**:
  1. Implement SQLite schema and manager in `jarvis/memory/db.py` (`user_facts` and `conversations` tables).
  2. Implement `MemoryStore` in `jarvis/memory/memory_store.py` (store, retrieve, search, clear).
  3. Implement `ContextManager` in `jarvis/llm/context_manager.py` injecting relevant facts into LLM system prompt.
  4. Build automated test suite `tests/test_memory.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_memory`.
  - Store fact, restart test process, verify fact is recalled accurately in LLM prompt.
- **Commit**: `feat(memory): implement SQLite persistent memory store and context injector`

---

### Phase 6: Safe Tool Integration & Web Search
- **Objective**: Provide safe, vetted tools with application-level security and explicit user confirmation.
- **Tasks**:
  1. Implement `ToolRegistry` with strict allowlist in `jarvis/tools/registry.py`.
  2. Implement `SafetyGatekeeper` in `jarvis/tools/safety.py`:
     - Hard enforcement: **Zero arbitrary shell command execution**.
     - Argument validation via Pydantic/dataclasses.
     - Mandatory confirmation requirement for consequential state-changing tools (`launch_approved_app`, `set_system_volume`).
  3. Implement read-only tools: `get_system_time`, `get_system_metrics`.
  4. Implement optional online `web_search` using `duckduckgo-search` (flagged as online).
  5. Implement vetted app launcher with pre-defined application dictionary (`code`, `notepad`, `calc`).
  6. Build test harness `tests/test_tools.py`.
- **Verification Criteria**:
  - Run `python -m tests.test_tools`.
  - Verify unapproved commands and arbitrary shell strings are strictly blocked.
  - Verify consequential tools prompt for explicit confirmation before executing.
- **Commit**: `feat(tools): add strict tool allowlist, safety confirmation gate, and DDG search`

---

### Phase 7: Full System Orchestration & Interactive Voice Loop
- **Objective**: Unify all modules into an interactive, voice-activated desktop assistant.
- **Tasks**:
  1. Implement `AssistantOrchestrator` in `jarvis/orchestrator.py` integrating the complete event pipeline:
     `IDLE` (Wake) $\rightarrow$ `LISTENING` (VAD) $\rightarrow$ `TRANSCRIBING` (STT) $\rightarrow$ `THINKING` (Ollama Llama 3.2) $\rightarrow$ `TOOL_EXECUTION` (Safe Gate) $\rightarrow$ `SPEAKING` (Echo Barrier Active) $\rightarrow$ `COOLDOWN` $\rightarrow$ `IDLE`.
  2. Implement `main.py` entrypoint with CLI flags (`--mode=offline|hybrid`, `--text-only`, `--debug`).
  3. Comprehensive end-to-end integration testing.
- **Verification Criteria**:
  - Run `python main.py --mode=offline`. Assistant responds to "Hey Jarvis" purely locally with SAPI5 voice.
  - Run `python main.py --mode=hybrid`. Assistant utilizes Edge TTS and web search when requested.
  - Verify acoustic echo barrier prevents assistant from transcribing its own speech.
- **Commit**: `feat(core): integrate full voice assistant orchestration loop with offline/hybrid modes`

---

## 6. Technical Risks & Safety Summary

| Risk | Impact | Application-Level Defense |
| :--- | :--- | :--- |
| **Python 3.14 Binary Wheel Incompatibility** | Medium | PyPI metadata verified for modern wheels (`ctranslate2`, `onnxruntime`, `sounddevice`). Fallback to Python 3.12/3.13 virtualenv prepared if unexpected C runtime issues occur (requires user approval). |
| **Acoustic Self-Transcription (Echo)** | High | State machine mutes `AudioCapture` during `SPEAKING` state and enforces a 400ms post-speech cooldown before resuming listening. |
| **Accidental or Malicious Shell Execution** | Critical | Strict tool allowlist; absolute prohibition on `shell=True`, `eval()`, or arbitrary shell command execution. State changes require explicit human confirmation. |
| **Privacy Leaks** | High | Clear offline mode with zero network packets. In hybrid mode, only TTS text and search queries travel over HTTPS; core conversational context remains local in Ollama. |
| **3B LLM Tool Calling Inaccuracies** | Medium | Strict Pydantic argument parsing, fallback regex, and dry-run validation in application code. |
