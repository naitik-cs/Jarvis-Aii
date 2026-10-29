# JARVIS AI Assistant - System Architecture

## 1. High-Level Architecture Overview

The JARVIS AI Voice Assistant follows an **Event-Driven, Pipeline Architecture** composed of decoupled, interface-driven modules. The architecture explicitly defines the boundary between **100% Local / Offline Components** and **Optional Online Enhancements**.

```
+===================================================================================+
|                                  USER HARDWARE                                    |
|                [ Microphone ]                        [ Speakers / Headset ]       |
+======================+=======================================^====================+
                       |                                       |
                       v                                       | (Audio Stream)
+--------------------------------------------------------------+--------------------+
|                               AUDIO HARDWARE LAYER                                |
|    AudioCapture (sounddevice)                      AudioPlayer (sounddevice)      |
|    - RAM Circular Buffer (No disk writes)          - Non-blocking async playback  |
+----------------------+---------------------------------------^--------------------+
                       | (Raw PCM)                             |
                       v                                       |
+--------------------------------------------------+           |
|            WAKE WORD & VAD (LOCAL)               |           |
|  - WakeWordDetector (openWakeWord / Vosk)        |           |
|  - VoiceActivityDetector (Energy/RMS VAD)        |           |
|  - Acoustic Echo Barrier (Mutes input on play)   |           |
+----------------------+---------------------------+           |
                       | (Speech Audio Chunk)                  |
                       v                                       |
+--------------------------------------------------+           |
|          SPEECH-TO-TEXT (STT) (LOCAL)            |           |
|  - BaseSTT (Pluggable Interface)                 |           |
|  - FasterWhisperEngine (tiny.en/base.en on CPU)  |           |
|  - Fallback: VoskEngine / WhisperCppEngine       |           |
+----------------------+---------------------------+           |
                       | (Transcribed Text)                    |
                       v                                       |
+--------------------------------------------------------------+--------------------+
|                         ORCHESTRATOR & ASSISTANT BRAIN (LOCAL)                    |
|                                                                                   |
|  +-----------------------------------------------------------------------------+  |
|  | ConversationManager: Prompt Templating, History Trimming, Memory Injection  |  |
|  +-----------------------------------------------------------------------------+  |
|                                     |                                             |
|                                     v                                             |
|  +-----------------------------------------------------------------------------+  |
|  | OllamaClient: Local REST API (http://localhost:11434)                       |  |
|  | Model: llama3.2:latest (Local 3B parameter weights)                         |  |
|  +-----------------------------------------------------------------------------+  |
|                                     |                                             |
|             +-----------------------+-----------------------+                     |
|             | (Normal Response Text)                        | (Tool Invocation)   |
|             v                                               v                     |
|  +---------------------------+             +-----------------------------------+  |
|  | Sentence Stream Bufferer  |             | Tool Dispatcher & Safety Guard    |  |
|  | (Splits text at . / ? / !)|             | - Strict Allowlist Enforcement    |  |
|  +--------------+------------+             | - Application-Level Permission Gate| |
|                 |                          +-----------------+-----------------+  |
|                 |                                            |                    |
|                 |                          +-----------------+-----------------+  |
|                 |                          | Safe Local Tools| Optional Online |  |
|                 |                          | - Time / Date   | - DuckDuckGo    |  |
|                 |                          | - System Stats  |   Search        |  |
|                 |                          | - App Launcher  |   (HTTPS)       |  |
|                 |                          | - Volume Control|                 |  |
|                 |                          | - SQLite Memory |                 |  |
|                 |                          +-----------------+-----------------+  |
|                 |                                            |                    |
|                 |                                            v                    |
|                 +<------------------- (Tool Result Summary) -+                    |
+-----------------+-----------------------------------------------------------------+
                  | (Sentence Chunks)
                  v
+-----------------------------------------------------------------------------------+
|                            TEXT-TO-SPEECH (TTS) LAYER                             |
|  BaseTTS (Pluggable Interface)                                                    |
|                                                                                   |
|  [ LOCAL / OFFLINE OPTION ]                  [ OPTIONAL ONLINE ENHANCEMENT ]      |
|  Pyttsx3Engine (Windows SAPI5)               EdgeTTSEngine (Neural Voices)        |
|  - 100% on-device                            - Requires internet (HTTPS)          |
|  - Built-in, zero network traffic            - Natural, lifelike human cadence    |
+-----------------------------------------------------------------------------------+
```

---

## 2. Core Components & Modular Design

### 2.1 Audio Ingestion, Wake Word & Pipeline Coordination
- **Microphone Permissions**: Windows 10/11 requires user permission for desktop applications to access the microphone. The application verifies device access on startup.
- **Background Listening & Memory Safety**: The `AudioCapture` service records into a rolling circular RAM buffer (`collections.deque` holding ~3 seconds of 16kHz 16-bit mono PCM). Idle audio is **never written to disk** and never transmitted across any network.
- **Wake Word Detection**:
  - Primary Engine: `openWakeWord` (running on CPU via `onnxruntime`).
  - Secondary Engine: `vosk` keyword recognizer.
  - Resource Usage: Evaluates 80ms audio frames with ~1–3% average CPU utilization.
  - False Activation Mitigation: Hard threshold (0.70+ confidence) and a 2-second refractory lockout following any trigger.
- **Acoustic Echo Prevention (Self-Transcription Barrier)**:
  - **Problem**: When JARVIS speaks through speakers, the microphone can pick up JARVIS's own voice and re-transcribe it, creating an infinite loop.
  - **Coordination Mechanism**:
    1. During state transition `THINKING` $\rightarrow$ `SPEAKING`, the orchestrator signals `AudioCapture` to enter `MUTED` mode.
    2. Any audio frames arriving during `SPEAKING` are immediately dropped and purged from the buffer.
    3. Once playback finishes, a **post-speech cooldown timer** (300ms–500ms) elapses to let room reverberations decay.
    4. Only after the cooldown does the audio capture unmute and return to `IDLE` listening.

```mermaid
sequenceDiagram
    autonumber
    participant Spk as Audio Output (TTS)
    participant Orch as Orchestrator
    participant Cap as Audio Capture (Mic)
    participant STT as STT / VAD

    Orch->>Cap: Set Mode: MUTED (Purge Buffer)
    Orch->>Spk: Play Synthesized Voice Chunks
    Note over Cap: Mic audio discarded (Echo Barrier)
    Spk-->>Orch: Playback Finished
    Orch->>Orch: Wait 400ms Post-Speech Cooldown
    Orch->>Cap: Set Mode: ACTIVE (Listening)
    Cap->>STT: Resume Streaming Audio
```

### 2.2 Local Speech-to-Text (STT) Subsystem
- **Interface**: `BaseSTT.transcribe(audio_bytes: bytes) -> str`
- **Selected Primary Engine: `FasterWhisperEngine`**:
  - **Model**: `tiny.en` (~75 MB) or `base.en` (~140 MB) running locally on CPU.
  - **Execution Engine**: CTranslate2 (INT8/FP16 quantization).
  - **Resource Footprint**: ~300 MB–500 MB RAM, 0 MB GPU VRAM required.
  - **Offline Status**: 100% offline execution; model weights stored locally in `data/models/`.
  - **Latency**: Transcribes a 3-second speech clip in ~200ms–400ms on modern x64 CPU.
- **Fallback Engines**:
  - `VoskEngine`: Small Kaldi model (`vosk-model-small-en-us-0.15`), ~40 MB, extremely low memory (~100 MB RAM).
  - `WhisperCppEngine`: Standalone pre-compiled Windows executable (`whisper-cli.exe`) invoked via Python `subprocess` if Python C-extensions fail.

### 2.3 Assistant Orchestrator & State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE : Startup & Device Check
    IDLE --> LISTENING : Wake Word Detected ("Hey Jarvis")
    LISTENING --> TRANSCRIBING : VAD Silence Detected (Speech Ended)
    TRANSCRIBING --> THINKING : Transcribed Text Emitted
    THINKING --> TOOL_EXECUTION : Tool Request Detected
    TOOL_EXECUTION --> THINKING : Tool Output Injected
    THINKING --> SPEAKING : Sentence Ready (Mic Capture Muted)
    SPEAKING --> COOLDOWN : Playback Finished
    COOLDOWN --> IDLE : 400ms Reverberation Decay (Mic Unmuted)
    ERROR --> IDLE : Graceful Reset
```

### 2.4 Ollama Integration (Llama 3.2)
- **Local Service**: Connects over localhost to Ollama REST API (`http://localhost:11434/api/chat`).
- **Prompt Architecture**:
  - System instructions enforce concise, natural conversational English.
  - Prohibits markdown tables, nested lists, and unpronounceable formatting.
- **Sentence-Streaming Pipeline**:
  - As Ollama streams tokens, the `SentenceBufferer` identifies punctuation boundaries (`.`, `!`, `?`, `\n`).
  - As soon as the first sentence completes, it is pushed to the TTS synthesis queue.
  - While sentence 1 is being synthesized and spoken, the LLM generates sentence 2. This reduces initial response latency from ~3.5s to < 1.0s.

### 2.5 Safe Tool Execution Architecture
- **Strict Allowlist Enforcement**: The application recognizes only pre-defined, vetted tool functions:
  ```
  ALLOWLIST = {
      "get_system_time":        ReadOnlyTool,
      "get_system_metrics":     ReadOnlyTool,
      "web_search":             OptionalOnlineTool,
      "set_system_volume":      ConsequentialTool,
      "launch_approved_app":    ConsequentialTool
  }
  ```
- **Absolute Shell Command Prohibition**:
  - The LLM is **never** permitted to generate or execute arbitrary shell commands or scripts.
  - No `shell=True`, `os.system()`, `eval()`, `exec()`, or dynamic PowerShell/CMD script generation exists in the codebase.
- **Application-Level Security & Validation**:
  - Arguments are strictly validated using Pydantic schemas before invocation.
  - `launch_approved_app` validates targets against a hardcoded dictionary of known application shortcuts (e.g., `{"vscode": "code", "notepad": "notepad.exe", "calculator": "calc.exe"}`). Arbitrary executable paths are rejected.
  - State-changing tools require affirmative human confirmation (voice or console prompt) before execution. If rejected or timed out, the action is aborted.
- **Web Search**:
  - Tagged as `is_online=True`.
  - Disabled by default when running in Full Offline Mode (`ENABLE_WEB_SEARCH=false`).

### 2.6 Text-to-Speech (TTS) Subsystem
- **Interface**: `BaseTTS.synthesize(text: str) -> Path`
- **Offline Engine (`Pyttsx3Engine`)**:
  - Uses Windows SAPI5 (`Microsoft David` / `Microsoft Zira`).
  - 100% local, zero latency, zero internet requirement.
  - Audio generated locally and played via `sounddevice`.
- **Optional Online Engine (`EdgeTTSEngine`)**:
  - Uses Microsoft Edge Neural TTS over HTTPS.
  - Delivers studio-grade voice realism.
  - Fallback logic: If network connection drops or times out, the system automatically falls back to `Pyttsx3Engine` without crashing.

### 2.7 Persistent Memory Store
- **Database**: SQLite (`data/jarvis.db`) using Python standard library `sqlite3`.
- **Tables**:
  - `user_facts`: Key-value store of user preferences and personal facts (e.g., user name, project preferences).
  - `conversations`: Timestamped session turns for context continuity.
- 100% local and file-based.

---

## 3. Operational Profiles

| Dimension | Full Offline Profile | Hybrid Online Profile |
| :--- | :--- | :--- |
| **LLM Reasoning** | Local Ollama (`llama3.2:latest`) | Local Ollama (`llama3.2:latest`) |
| **Wake Word** | Local `openWakeWord` / `vosk` | Local `openWakeWord` / `vosk` |
| **Speech-to-Text** | Local `faster-whisper` / `vosk` | Local `faster-whisper` / `vosk` |
| **Text-to-Speech** | **Windows SAPI5 (`pyttsx3`)** | **Microsoft Edge Neural TTS** |
| **Web Search** | Disabled | **DuckDuckGo Search (HTTPS)** |
| **System Tools** | Local (Time, Stats, Approved Apps) | Local (Time, Stats, Approved Apps) |
| **Memory** | Local SQLite (`data/jarvis.db`) | Local SQLite (`data/jarvis.db`) |
| **Internet Dependency**| **Zero (0% network traffic)** | **Partial (TTS audio & Search only)**|
| **Privacy Guarantee** | 100% on-device | LLM prompts local; search/TTS use HTTPS |
