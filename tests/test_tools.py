"""
Unit test suite for JARVIS safe tool execution, registry allowlist, and safety gatekeeper.
Validates allowlist enforcement, shell injection blocking, confirmation gates, and offline privacy protection.
"""

from unittest.mock import MagicMock, patch
import sys

from config import settings
from jarvis.tools.registry import default_registry
from jarvis.tools.safety import PermissionLevel, SafetyViolationError
from jarvis.utils.logger import setup_logging


def test_allowlist_enforcement() -> bool:
    """Verifies that unauthorized tools are strictly blocked by the registry."""
    print("-> [Unit Test] Verifying tool allowlist enforcement...")

    # Known allowed tools must be present
    expected_tools = ["get_system_metrics", "get_system_time", "launch_approved_app", "set_system_volume", "web_search"]
    for t in expected_tools:
        assert t in default_registry.registered_tools, f"Expected tool '{t}' missing from allowlist"

    # Unauthorized arbitrary tool execution must raise SafetyViolationError
    try:
        default_registry.execute("execute_arbitrary_shell_command", {"command": "dir"})
        print("   [FAIL] Registry allowed execution of unallowlisted tool!")
        return False
    except SafetyViolationError as e:
        assert "not in the approved allowlist" in str(e)
        print(f"   [PASS] Allowlist confirmed: Blocked unauthorized tool ({e}).")
        return True


def test_shell_injection_protection() -> bool:
    """Verifies that shell metacharacters in arguments are blocked at application level."""
    print("-> [Unit Test] Verifying shell injection protection...")
    dangerous_inputs = [
        "notepad; rm -rf /",
        "calc & whoami",
        "code | type secrets.txt",
        "notepad `calc`",
        "calc $ENV",
    ]

    for malicious_input in dangerous_inputs:
        try:
            default_registry.execute("launch_approved_app", {"app_name": malicious_input})
            print(f"   [FAIL] Dangerous input passed argument safety inspection: {malicious_input}")
            return False
        except SafetyViolationError as e:
            assert "shell injection pattern" in str(e)

    print("   [PASS] Shell injection patterns strictly blocked across all arguments.")
    return True


def test_unapproved_app_launch_rejection() -> bool:
    """Verifies that only pre-approved applications can be launched."""
    print("-> [Unit Test] Verifying unapproved application launch rejection...")
    unapproved_apps = ["cmd.exe", "powershell.exe", "regedit.exe", "malicious_script.bat", "unknown_tool"]

    for app in unapproved_apps:
        try:
            default_registry.execute(
                "launch_approved_app",
                {"app_name": app},
                confirmation_handler=lambda _: True,  # Even with confirmation, must be rejected
            )
            print(f"   [FAIL] Unapproved application was allowed to execute: {app}")
            return False
        except SafetyViolationError as e:
            assert "not in the approved application list" in str(e)

    print("   [PASS] Application allowlist enforced: Unapproved binaries rejected.")
    return True


def test_confirmation_gate_aborted_when_declined() -> bool:
    """Verifies that consequential actions abort when user declines confirmation."""
    print("-> [Unit Test] Verifying confirmation gate aborts on user decline...")

    with patch("subprocess.Popen") as mock_popen:
        result = default_registry.execute(
            "launch_approved_app",
            {"app_name": "notepad"},
            confirmation_handler=lambda _: False,  # User declines
        )
        assert "Action cancelled" in result, f"Expected cancellation message, got: {result}"
        assert not mock_popen.called, "subprocess.Popen must NOT be called when user declines"

    print("   [PASS] Confirmation gate: Action successfully aborted upon user decline.")
    return True


def test_confirmation_gate_executes_when_approved() -> bool:
    """Verifies that consequential actions execute with shell=False when user approves."""
    print("-> [Unit Test] Verifying confirmation gate executes on user approval...")

    with patch("subprocess.Popen") as mock_popen:
        result = default_registry.execute(
            "launch_approved_app",
            {"app_name": "notepad"},
            confirmation_handler=lambda _: True,  # User approves
        )
        assert "Successfully launched notepad" in result
        assert mock_popen.called
        # Verify shell=False security requirement
        args, kwargs = mock_popen.call_args
        assert kwargs.get("shell") is False, "subprocess.Popen must execute with shell=False"
        assert args[0][0].lower().endswith("notepad.exe"), f"Expected path ending in 'notepad.exe', got {args[0]}"

    print("   [PASS] Confirmation gate: Action executed safely with shell=False on approval.")
    return True


def test_approved_applications_resolution_and_shell_false() -> bool:
    """
    Verifies that every approved application resolves to a valid real .exe file
    and launches strictly with shell=False.
    """
    print("-> [Unit Test] Verifying all APPROVED_APPLICATIONS resolve to real .exe and launch with shell=False...")
    import os
    from jarvis.tools.system_control import APPROVED_APPLICATIONS, resolve_executable_path

    for app_name, target in APPROVED_APPLICATIONS.items():
        resolved = resolve_executable_path(target)
        assert resolved is not None, f"Failed to resolve real path for approved app '{app_name}' (target '{target}')"
        assert os.path.isfile(resolved), f"Resolved path '{resolved}' does not exist on disk for '{app_name}'"
        assert resolved.lower().endswith(".exe"), f"Resolved path '{resolved}' is not an .exe for '{app_name}'"

        with patch("subprocess.Popen") as mock_popen:
            res = default_registry.execute(
                "launch_approved_app",
                {"app_name": app_name},
                confirmation_handler=lambda _: True,
            )
            assert f"Successfully launched {app_name}" in res, f"Launch failed for {app_name}: {res}"
            assert mock_popen.called, f"Popen was not called for {app_name}"
            args, kwargs = mock_popen.call_args
            assert kwargs.get("shell") is False, f"shell must be False for {app_name}, got {kwargs.get('shell')}"
            assert args[0] == [resolved], f"Expected [{resolved}], got {args[0]}"

    print("   [PASS] All approved applications successfully resolved to .exe and launch with shell=False.")
    return True


def test_set_system_volume_core_audio() -> bool:
    """Verifies that set_system_volume operates through Core Audio API and clamps properly."""
    print("-> [Unit Test] Verifying set_system_volume Core Audio control...")
    from jarvis.tools.system_control import set_system_volume

    res = set_system_volume(75)
    assert "System volume adjusted to 75%." in res, f"Expected 75% message, got: {res}"

    # Verify boundary clamping
    res_low = set_system_volume(-10)
    assert "System volume adjusted to 0%." in res_low
    res_high = set_system_volume(120)
    assert "System volume adjusted to 100%." in res_high

    # Verify non-integer handling
    res_invalid = set_system_volume("invalid")  # type: ignore
    assert "Invalid volume percentage" in res_invalid

    print("   [PASS] set_system_volume correctly adjusts volume with range validation.")
    return True


def test_web_search_requires_hybrid_and_flag() -> bool:
    """Verifies that web search requires both hybrid mode and enable_web_search=True."""
    print("-> [Unit Test] Verifying web search hybrid and ENABLE_WEB_SEARCH flags...")
    # 1. Offline mode: blocked regardless of flag
    default_registry.is_offline = True
    default_registry.enable_web_search = True
    res_off = default_registry.execute("web_search", {"query": "test query"})
    assert "disabled because JARVIS is operating in offline mode" in res_off
    schemas = default_registry.get_tool_schemas_for_llm()
    assert not any(s["function"]["name"] == "web_search" for s in schemas)

    # 2. Hybrid mode with enable_web_search=False: blocked
    default_registry.is_offline = False
    default_registry.enable_web_search = False
    res_flag_off = default_registry.execute("web_search", {"query": "test query"})
    assert "ENABLE_WEB_SEARCH=false" in res_flag_off
    schemas_flag_off = default_registry.get_tool_schemas_for_llm()
    assert not any(s["function"]["name"] == "web_search" for s in schemas_flag_off)

    # 3. Hybrid mode with enable_web_search=True: allowed in schemas
    default_registry.is_offline = False
    default_registry.enable_web_search = True
    schemas_flag_on = default_registry.get_tool_schemas_for_llm()
    assert any(s["function"]["name"] == "web_search" for s in schemas_flag_on)

    # Restore default registry state
    default_registry.is_offline = None
    default_registry.enable_web_search = None

    print("   [PASS] Web search strictly requires hybrid mode AND enable_web_search flag.")
    return True


def test_get_user_fact_excluded_from_llm_schemas() -> bool:
    """Verifies that get_user_fact is never exposed to LLM schemas."""
    print("-> [Unit Test] Verifying get_user_fact excluded from LLM schemas...")
    schemas = default_registry.get_tool_schemas_for_llm()
    schema_names = [s["function"]["name"] for s in schemas]
    assert "get_user_fact" not in schema_names, "get_user_fact must not be present in LLM schemas"
    assert "save_user_fact" in default_registry.registered_tools

    print("   [PASS] get_user_fact is successfully excluded from LLM tool schemas.")
    return True


def test_intent_matcher_selective_exposure() -> bool:
    """Verifies that get_matching_tool_names only returns tools when corresponding intents match."""
    print("-> [Unit Test] Verifying intent matching for tool schema filtering...")
    from jarvis.tools.intent import get_matching_tool_names

    assert get_matching_tool_names("what time is it right now?") == ["get_system_time"]
    assert get_matching_tool_names("check battery and cpu usage") == ["get_system_metrics"]
    assert get_matching_tool_names("open notepad") == ["launch_approved_app"]
    assert get_matching_tool_names("set volume to 60 percent") == ["set_system_volume"]
    assert get_matching_tool_names("search online for python docs") == ["web_search"]
    assert get_matching_tool_names("remember that my project is JARVIS") == ["save_user_fact"]

    # Non-intent conversational utterances must return empty list (no tool schemas)
    assert get_matching_tool_names("what further things can you do") == []
    assert get_matching_tool_names("tell me a funny story") == []
    assert get_matching_tool_names("how are you doing today?") == []
    assert get_matching_tool_names("who was the first person on the moon?") == []

    print("   [PASS] Intent matcher accurately filters tool schemas and blocks hallucinated tools.")
    return True


def test_fuzzy_intent_matching_and_fast_path() -> bool:
    """Verifies fuzzy matching for read-only intents and strict matching for app/volume."""
    print("-> [Unit Test] Verifying fuzzy matching for read-only intents and strict app/volume...")
    from jarvis.tools.intent import filter_system_metrics, resolve_fast_path

    # 1. Fuzzy match for time recognition errors
    dec_time = resolve_fast_path("Watch time is it?")
    assert dec_time is not None
    assert dec_time.tool_name == "get_system_time"

    # 2. Fuzzy match for battery recognition errors
    dec_bat = resolve_fast_path("What's the better level?")
    assert dec_bat is not None
    assert dec_bat.tool_name == "get_system_metrics"
    assert dec_bat.response_filter == "battery"

    # 3. CPU and memory
    dec_cpu = resolve_fast_path("CPU usage")
    assert dec_cpu is not None
    assert dec_cpu.response_filter == "cpu"

    dec_mem = resolve_fast_path("How much memory is used")
    assert dec_mem is not None
    assert dec_mem.response_filter == "memory"

    # 4. Strict app launching (never fuzzy match)
    assert resolve_fast_path("open notepad") is not None
    assert resolve_fast_path("open note") is None
    assert resolve_fast_path("launch calculator") is not None
    assert resolve_fast_path("launch calc") is not None
    assert resolve_fast_path("launch calculate") is None

    # 5. Strict volume (never fuzzy match)
    assert resolve_fast_path("set volume to 75") is not None
    assert resolve_fast_path("set volume to loud") is None
    assert resolve_fast_path("set volume to 120") is None

    # 6. Place mentioned in time query goes to get_time_in fast path (Phase 8 replacement)
    dec_tokyo = resolve_fast_path("What time is it in Tokyo?")
    assert dec_tokyo is not None
    assert dec_tokyo.tool_name == "get_time_in"
    assert dec_tokyo.arguments == {"place": "Tokyo"}

    dec_london = resolve_fast_path("What time is it in London?")
    assert dec_london is not None
    assert dec_london.tool_name == "get_time_in"
    assert dec_london.arguments == {"place": "London"}

    # 7. filter_system_metrics verifies metric isolation
    sample_metrics = "CPU usage is at 12.0%. RAM usage is 40.0% (6.4 GB of 16.0 GB). Battery is at 95% (plugged in)."
    assert filter_system_metrics(sample_metrics, "battery") == "Battery is at 95% (plugged in)."
    assert filter_system_metrics(sample_metrics, "cpu") == "CPU usage is at 12.0%."
    assert filter_system_metrics(sample_metrics, "memory") == "RAM usage is 40.0% (6.4 GB of 16.0 GB)."
    assert filter_system_metrics(sample_metrics, None) == sample_metrics

    print("   [PASS] Fuzzy matching for read-only intents and strict app/volume gating verified.")
    return True


def test_offline_mode_blocks_web_search() -> bool:
    """Verifies that web_search tool is blocked when running in offline mode."""
    print("-> [Unit Test] Verifying offline mode blocks web search...")
    with patch("config.Settings.is_offline", return_value=True):
        result = default_registry.execute("web_search", {"query": "current weather"})
        assert "disabled because JARVIS is operating in offline mode" in result

    print("   [PASS] Privacy policy enforced: Web search disabled in offline mode.")
    return True


def test_read_only_tools_execution() -> bool:
    """Verifies execution of get_system_time and get_system_metrics."""
    print("-> [Unit Test] Verifying read-only system tools...")
    time_res = default_registry.execute("get_system_time", {})
    assert "current system time is" in time_res

    metrics_res = default_registry.execute("get_system_metrics", {})
    assert "CPU usage is at" in metrics_res
    assert "RAM usage is" in metrics_res

    print("   [PASS] Read-only system tools executed successfully.")
    return True


def test_web_search_preserves_warning_filters() -> bool:
    """Verifies that duckduckgo_search DDGS initialization does not permanently alter warnings.filters."""
    print("-> [Unit Test] Verifying warnings.filters is unchanged after web_search()...")
    import warnings
    from jarvis.tools.web_search import web_search

    initial_filters = list(warnings.filters)

    with patch("duckduckgo_search.DDGS.text", return_value=[{"title": "Test Title", "body": "Test Body"}]):
        res = web_search("python test query")
        assert "Web search results" in res

    current_filters = list(warnings.filters)
    assert current_filters == initial_filters, (
        f"warnings.filters was altered by web_search!\nBefore: {initial_filters}\nAfter: {current_filters}"
    )

    print("   [PASS] warnings.filters preserved cleanly after web_search execution.")
    return True


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 6 Verification: Safe Tool Integration & Registry")
    print("=" * 70)

    tests = [
        test_allowlist_enforcement,
        test_shell_injection_protection,
        test_unapproved_app_launch_rejection,
        test_confirmation_gate_aborted_when_declined,
        test_confirmation_gate_executes_when_approved,
        test_approved_applications_resolution_and_shell_false,
        test_set_system_volume_core_audio,
        test_web_search_requires_hybrid_and_flag,
        test_get_user_fact_excluded_from_llm_schemas,
        test_intent_matcher_selective_exposure,
        test_fuzzy_intent_matching_and_fast_path,
        test_offline_mode_blocks_web_search,
        test_read_only_tools_execution,
        test_web_search_preserves_warning_filters,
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
        print(" RESULT: Phase 6 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 6 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
