"""
Windows system diagnostic and control tools for JARVIS.
All tools adhere to strict parameter validation and safe execution controls.
Arbitrary shell execution is strictly prohibited.
"""

from datetime import datetime
import os
import shutil
import subprocess
import sys
from typing import Any
import winreg

import ctypes
from comtypes import GUID, COMMETHOD, HRESULT, IUnknown
import psutil

from jarvis.tools.registry import default_registry
from jarvis.tools.safety import PermissionLevel, SafetyViolationError
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.system")

# Windows Core Audio COM Interface definitions
CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
IID_IMMDeviceEnumerator = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
IID_IAudioEndpointVolume = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")


class IAudioEndpointVolume(IUnknown):
    _iid_ = IID_IAudioEndpointVolume
    _methods_ = [
        COMMETHOD([], HRESULT, "RegisterControlChangeNotify"),
        COMMETHOD([], HRESULT, "UnregisterControlChangeNotify"),
        COMMETHOD([], HRESULT, "GetChannelCount", (["out"], ctypes.POINTER(ctypes.c_uint), "pnChannelCount")),
        COMMETHOD([], HRESULT, "SetMasterVolumeLevel", (["in"], ctypes.c_float, "fLevelDB"), (["in"], ctypes.c_void_p, "pguidEventContext")),
        COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar", (["in"], ctypes.c_float, "fLevel"), (["in"], ctypes.c_void_p, "pguidEventContext")),
        COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], ctypes.POINTER(ctypes.c_float), "pfLevelDB")),
        COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], ctypes.POINTER(ctypes.c_float), "pfLevel")),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "Activate",
            (["in"], ctypes.POINTER(GUID), "iid"),
            (["in"], ctypes.c_uint, "dwClsCtx"),
            (["in"], ctypes.c_void_p, "pActivationParams"),
            (["out"], ctypes.POINTER(ctypes.POINTER(IUnknown)), "ppInterface"),
        ),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = IID_IMMDeviceEnumerator
    _methods_ = [
        COMMETHOD([], HRESULT, "EnumAudioEndpoints"),
        COMMETHOD(
            [],
            HRESULT,
            "GetDefaultAudioEndpoint",
            (["in"], ctypes.c_uint, "dataFlow"),
            (["in"], ctypes.c_uint, "role"),
            (["out"], ctypes.POINTER(ctypes.POINTER(IMMDevice)), "ppEndpoint"),
        ),
    ]


def resolve_executable_path(target: str) -> str | None:
    """
    Safely resolves real executable file paths without using any shell.
    Resolves targets using shutil.which, Windows App Paths registry,
    and standard installation directories.
    """
    clean_target = target.strip()
    if not clean_target:
        return None

    # 1. Direct which if it resolves to an existing .exe
    found = shutil.which(clean_target)
    if found and found.lower().endswith(".exe") and os.path.isfile(found):
        return found

    # If found is a .cmd or .bat (e.g. code.cmd), look for adjacent/parent Code.exe
    if found and (found.lower().endswith(".cmd") or found.lower().endswith(".bat")):
        parent_dir = os.path.dirname(os.path.dirname(found))
        for cand in [os.path.join(parent_dir, "Code.exe"), os.path.join(parent_dir, clean_target + ".exe")]:
            if os.path.isfile(cand):
                return cand

    # 2. Check App Paths in Registry (HKLM and HKCU, 64-bit and 32-bit views)
    exe_names = [clean_target if clean_target.endswith(".exe") else clean_target + ".exe"]
    if clean_target in ("code", "vscode"):
        exe_names = ["Code.exe"]
    elif clean_target in ("browser", "edge"):
        exe_names = ["msedge.exe"]

    for exe_name in exe_names:
        for root in [winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER]:
            for view in [0, winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY]:
                try:
                    sub_key = f"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{exe_name}"
                    key = winreg.OpenKey(root, sub_key, 0, winreg.KEY_READ | view)
                    val, _ = winreg.QueryValueEx(key, "")
                    winreg.CloseKey(key)
                    clean_val = val.strip('\"')
                    if clean_val and os.path.isfile(clean_val):
                        return clean_val
                except OSError:
                    pass

    # 3. Known standard install locations
    common_candidates: list[str] = []
    if clean_target in ("vscode", "code"):
        common_candidates.extend([
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft VS Code\Code.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft VS Code\Code.exe"),
        ])
    elif clean_target in ("browser", "edge", "msedge.exe"):
        common_candidates.extend([
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"),
        ])
    elif clean_target in ("notepad", "notepad.exe"):
        common_candidates.extend([
            os.path.expandvars(r"%SystemRoot%\System32\notepad.exe"),
            os.path.expandvars(r"%SystemRoot%\notepad.exe"),
        ])
    elif clean_target in ("calculator", "calc", "calc.exe"):
        common_candidates.extend([
            os.path.expandvars(r"%SystemRoot%\System32\calc.exe"),
        ])
    elif clean_target in ("paint", "mspaint.exe"):
        common_candidates.extend([
            os.path.expandvars(r"%SystemRoot%\System32\mspaint.exe"),
        ])
    elif clean_target in ("explorer", "explorer.exe"):
        common_candidates.extend([
            os.path.expandvars(r"%SystemRoot%\explorer.exe"),
        ])

    for cand in common_candidates:
        if os.path.isfile(cand):
            return cand

    return None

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
    """Returns human-readable system time and date in Day-Month-Year order."""
    now = datetime.now()
    formatted = now.strftime("%A, %d %B %Y at %I:%M %p")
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
    resolved_path = resolve_executable_path(target_executable)

    if not resolved_path or not os.path.isfile(resolved_path):
        msg = f"Could not locate executable for '{clean_app}' on this system."
        logger.error(msg)
        return msg

    try:
        # Crucial security guarantee: shell=False, executable array only
        subprocess.Popen([resolved_path], shell=False)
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
    Uses Windows Core Audio APIs (IMMDeviceEnumerator / IAudioEndpointVolume) without shell commands.
    """
    try:
        vol = max(0, min(100, int(volume_percent)))
    except (ValueError, TypeError):
        return "Invalid volume percentage: must be an integer between 0 and 100."

    try:
        import comtypes
        import comtypes.client

        try:
            comtypes.CoInitialize()
        except Exception:
            pass

        enumerator = comtypes.client.CreateObject(CLSID_MMDeviceEnumerator, interface=IMMDeviceEnumerator)
        endpoint = enumerator.GetDefaultAudioEndpoint(0, 1)  # 0 = eRender, 1 = eMultimedia
        ptr = endpoint.Activate(ctypes.byref(IID_IAudioEndpointVolume), 23, None)
        volume = ptr.QueryInterface(IAudioEndpointVolume)
        volume.SetMasterVolumeLevelScalar(vol / 100.0, None)
        logger.info(f"System volume adjusted to {vol}% via Windows Core Audio API.")
        return f"System volume adjusted to {vol}%."
    except Exception as e:
        msg = f"Failed to adjust system volume via Core Audio API: {e}"
        logger.error(msg)
        return msg
