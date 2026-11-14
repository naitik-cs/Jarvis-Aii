"""
Application-level safety guardrails and permission enforcement for JARVIS.
Strictly blocks arbitrary shell commands and enforces human confirmation for state-changing actions.
"""

from collections.abc import Callable
from enum import Enum
import re
from typing import Any
import urllib.parse

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.safety")


class PermissionLevel(str, Enum):
    """Execution authorization level for tools."""
    ALLOW_AUTO = "auto"                              # Safe read-only actions (time, stats)
    REQUIRE_USER_CONFIRMATION = "require_confirmation" # Consequential / state-changing actions


class SafetyViolationError(Exception):
    """Raised when an unauthorized, unvetted, or unsafe action is attempted."""
    pass


# Disallowed shell metacharacters to strictly block command injection
_SHELL_INJECTION_PATTERN = re.compile(r'[;&|`$><\n\r]')

# Allowed HTTPS outbound hosts for live information and web search
ALLOWED_OUTBOUND_HOSTS: set[str] = {
    "geocoding-api.open-meteo.com",
    "api.open-meteo.com",
    "news.google.com",
    "en.wikipedia.org",
    "duckduckgo.com",
    "html.duckduckgo.com",
    "api.duckduckgo.com",
    "links.duckduckgo.com",
}


def assert_allowed_outbound_url(url: str) -> None:
    """
    Validates that an outbound HTTP request targets an approved host over HTTPS.

    Raises:
        SafetyViolationError: If protocol is insecure or host is not allowlisted.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        msg = f"Security Violation: Insecure scheme '{parsed.scheme}'. Only HTTPS is permitted."
        logger.error(msg)
        raise SafetyViolationError(msg)

    host = parsed.netloc.lower().split(":")[0]
    if host not in ALLOWED_OUTBOUND_HOSTS:
        msg = f"Security Violation: Host '{host}' is not in the approved outbound allowlist."
        logger.error(msg)
        raise SafetyViolationError(msg)


def assert_safe_argument(arg_name: str, value: Any) -> None:
    """
    Validates that a string argument contains no shell metacharacters or dangerous symbols.

    Raises:
        SafetyViolationError: If dangerous characters or injection patterns are detected.
    """
    if isinstance(value, str):
        if _SHELL_INJECTION_PATTERN.search(value):
            msg = (
                f"Security Violation: Argument '{arg_name}' contains prohibited characters "
                f"matching shell injection pattern."
            )
            logger.error(msg)
            raise SafetyViolationError(msg)


def default_console_confirmation_handler(action_description: str) -> bool:
    """
    Default interactive console handler asking the user for confirmation.
    """
    prompt = f"\n[JARVIS SAFETY GATE] {action_description}\nConfirm execution? [y/N]: "
    try:
        response = input(prompt).strip().lower()
        confirmed = response in ("y", "yes")
        if confirmed:
            logger.info(f"User approved action: {action_description}")
        else:
            logger.warning(f"User declined action: {action_description}")
        return confirmed
    except (KeyboardInterrupt, EOFError):
        logger.warning(f"Confirmation aborted by user: {action_description}")
        return False
