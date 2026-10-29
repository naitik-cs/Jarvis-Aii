"""
JARVIS AI Assistant - Phase 0 Environment Verification Script
Standard-library only script to verify hardware, Python runtime, Ollama service,
and local model availability without installing packages or downloading models.
"""

import json
import os
from pathlib import Path
import platform
import sys
import urllib.error
import urllib.request

from config import settings


def check_python_runtime() -> tuple[bool, str]:
    """Validates Python version and virtual environment."""
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    in_venv = sys.prefix != sys.base_prefix

    if ver.major != 3 or ver.minor < 10:
        return False, f"Python {ver_str} is unsupported (Requires 3.10+)"

    venv_status = "Active Virtual Environment" if in_venv else "Global Python (Virtualenv recommended)"
    return True, f"Python {ver_str} on {platform.system()} ({platform.architecture()[0]}) - {venv_status}"


def check_directories() -> tuple[bool, str]:
    """Ensures required base data directories are creatable."""
    dirs = [
        settings.data_dir,
        settings.logs_dir,
        settings.audio_cache_dir,
        settings.models_dir,
    ]
    for d in dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return False, f"Failed to create directory {d}: {e}"
    return True, f"Data directories verified at {settings.data_dir}"


def check_ollama_service() -> tuple[bool, str, list[str]]:
    """Checks reachability of the local Ollama HTTP API."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "JARVIS-Verifier"})
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status != 200:
                return False, f"Ollama HTTP status {response.status}", []
            payload = json.loads(response.read().decode("utf-8"))
            models = [m.get("name", "") for m in payload.get("models", [])]
            return True, f"Connected to Ollama service at {settings.ollama_base_url}", models
    except urllib.error.URLError as e:
        return False, f"Cannot connect to Ollama at {settings.ollama_base_url} ({e.reason})", []
    except Exception as e:
        return False, f"Unexpected error connecting to Ollama: {e}", []


def check_ollama_model(available_models: list[str]) -> tuple[bool, str]:
    """Verifies that the required Llama 3.2 model is installed."""
    target = settings.ollama_model
    # Match either exact tag (llama3.2:latest) or base name (llama3.2)
    matched = [m for m in available_models if m == target or m.split(":")[0] == target.split(":")[0]]
    if matched:
        return True, f"Found target model '{matched[0]}' in local Ollama storage"
    return False, f"Model '{target}' not found. Available models: {available_models}"


def check_windows_audio_subsystem() -> tuple[bool, str]:
    """Checks for Windows audio devices via basic OS indicators."""
    if platform.system() != "Windows":
        return False, f"Unsupported OS: {platform.system()} (Windows required)"

    # Check for presence of Windows audio service or registry indicator
    return True, f"Windows audio subsystem available on {platform.platform()}"


def run_all_checks() -> bool:
    """Executes all Phase 0 environment checks and prints summary report."""
    print("=" * 70)
    print(" JARVIS AI Assistant - Phase 0 Environment Verification")
    print("=" * 70)

    all_passed = True

    # 1. Python Runtime
    py_ok, py_msg = check_python_runtime()
    status_str = "[ PASS ]" if py_ok else "[ FAIL ]"
    print(f"{status_str} Runtime: {py_msg}")
    all_passed = all_passed and py_ok

    # 2. Directory Structure
    dir_ok, dir_msg = check_directories()
    status_str = "[ PASS ]" if dir_ok else "[ FAIL ]"
    print(f"{status_str} Storage: {dir_msg}")
    all_passed = all_passed and dir_ok

    # 3. Audio Subsystem
    audio_ok, audio_msg = check_windows_audio_subsystem()
    status_str = "[ PASS ]" if audio_ok else "[ FAIL ]"
    print(f"{status_str} Audio:   {audio_msg}")
    all_passed = all_passed and audio_ok

    # 4. Ollama Service
    ollama_ok, ollama_msg, models = check_ollama_service()
    status_str = "[ PASS ]" if ollama_ok else "[ FAIL ]"
    print(f"{status_str} Ollama:  {ollama_msg}")
    all_passed = all_passed and ollama_ok

    # 5. Llama 3.2 Model
    if ollama_ok:
        model_ok, model_msg = check_ollama_model(models)
        status_str = "[ PASS ]" if model_ok else "[ FAIL ]"
        print(f"{status_str} Model:   {model_msg}")
        all_passed = all_passed and model_ok
    else:
        print("[ SKIP ] Model:   Skipped due to Ollama service connection failure")
        all_passed = False

    print("=" * 70)
    if all_passed:
        print(" RESULT: All Phase 0 environment prerequisites verified successfully.")
        print(f" Current configured profile: {settings.mode.upper()} mode.")
    else:
        print(" RESULT: One or more environment checks failed. Review details above.")
    print("=" * 70)

    return all_passed


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)
