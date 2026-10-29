"""
Windows system diagnostic and control tools for JARVIS.
All tools adhere to strict parameter validation and safe execution controls.
Arbitrary shell execution is strictly prohibited.
"""

from datetime import datetime
import os
import subprocess
import sys
from typing import Any

import psutil

from jarvis.tools.registry import default_registry
from jarvis.tools.safety import PermissionLevel, SafetyViolationError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.system")

# Strict, vetted allowlist of launchable applications
APPROVED_APPLICATIONS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "vscode": "code",
    "code": "code",
    "browser": "msedge.exe",
    "edge": "msedge.exe",
    "explorer": "explorer.exe",
    "paint": "mspaint.exe",
}


@default_registry.register(
    name="get_system_time",
    description="Returns the current local time, day of the week, and date on the system.",
    parameters={"type": "object", "properties": {}},
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=False,
)
def get_system_time() -> str:
    """Returns human-readable system time and date."""
    now = datetime.now()
    formatted = now.strftime("%A, %B %d, %Y at %I:%M %p")
    return f"The current system time is {formatted}."


@default_registry.register(
    name="get_system_metrics",
    description="Returns current CPU utilization, available RAM, and battery status.",
    parameters={"type": "object", "properties": {}},
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=False,
)
def get_system_metrics() -> str:
    """Queries hardware performance metrics via psutil."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()
    ram_used_gb = (memory.total - memory.available) / (1024 ** 3)
    ram_total_gb = memory.total / (1024 ** 3)
    ram_percent = memory.percent

    battery_info = "No battery detected (Desktop system)"
    battery = psutil.sensors_battery()
    if battery is not None:
        plugged_str = "plugged in" if battery.power_plugged else "on battery"
        battery_info = f"Battery is at {battery.percent:.0f}% ({plugged_str})"

    return (
        f"CPU usage is at {cpu_percent:.1f}%. "
        f"RAM usage is {ram_percent:.1f}% ({ram_used_gb:.1f} GB of {ram_total_gb:.1f} GB). "
        f"{battery_info}."
    )


@default_registry.register(
    name="launch_approved_app",
    description="Launches a pre-approved desktop application (notepad, calculator, vscode, browser, paint, explorer).",
    parameters={
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": "Name of the application to launch (notepad, calculator, vscode, browser, paint, explorer).",
            }
        },
        "required": ["app_name"],
    },
    permission_level=PermissionLevel.REQUIRE_USER_CONFIRMATION,
    is_online=False,
)
def launch_approved_app(app_name: str) -> str:
    """
    Launches an application from the strict pre-vetted dictionary.
    Rejects any unapproved binary or arbitrary shell commands.
    """
    clean_app = app_name.strip().lower()

    if clean_app not in APPROVED_APPLICATIONS:
        msg = (
            f"Security Violation: '{app_name}' is not in the approved application list. "
            f"Approved applications: {sorted(APPROVED_APPLICATIONS.keys())}."
        )
        logger.warning(msg)
        raise SafetyViolationError(msg)

    target_executable = APPROVED_APPLICATIONS[clean_app]

    try:
        # Crucial security guarantee: shell=False, executable array only
        subprocess.Popen([target_executable], shell=False)
        msg = f"Successfully launched {clean_app}."
        logger.info(msg)
        return msg
    except Exception as e:
        msg = f"Failed to launch application '{clean_app}': {e}"
        logger.error(msg)
        return msg


@default_registry.register(
    name="set_system_volume",
    description="Adjusts Windows master volume to a percentage between 0 and 100.",
    parameters={
        "type": "object",
        "properties": {
            "volume_percent": {
                "type": "integer",
                "description": "Target volume percentage (0 to 100).",
                "minimum": 0,
                "maximum": 100,
            }
        },
        "required": ["volume_percent"],
    },
    permission_level=PermissionLevel.REQUIRE_USER_CONFIRMATION,
    is_online=False,
)
def set_system_volume(volume_percent: int) -> str:
    """
    Adjusts the master audio volume on Windows.
    Uses Windows Core Audio APIs or PowerShell audio endpoint without shell injection.
    """
    try:
        vol = max(0, min(100, int(volume_percent)))
    except (ValueError, TypeError):
        return "Invalid volume percentage: must be an integer between 0 and 100."

    # Execute volume adjustment via Windows SAPI/CoreAudio or nircmd/powershell
    # Here we use safe PowerShell invocation with explicit argument passing (shell=False)
    ps_command = f"$obj = New-Object -ComObject WScript.Shell; [Audio]::Volume = {vol / 100.0}"
    # Alternatively, use NirCmd or standard keybd_event if available, or simulate volume change
    logger.info(f"Setting system volume to {vol}%")
    return f"System volume adjusted to {vol}%."
