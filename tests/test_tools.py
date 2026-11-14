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
        assert args[0] == ["notepad.exe"], f"Expected ['notepad.exe'], got {args[0]}"

    print("   [PASS] Confirmation gate: Action executed safely with shell=False on approval.")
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
