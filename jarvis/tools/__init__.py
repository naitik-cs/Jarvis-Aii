"""
Tool registry, safe execution, and system control subsystem for JARVIS.
"""

from jarvis.tools.registry import ToolDefinition, ToolRegistry, default_registry
from jarvis.tools.safety import PermissionLevel, SafetyViolationError
# Import tools to trigger registration with default_registry
import jarvis.tools.system_control
import jarvis.tools.web_search
import jarvis.tools.memory_tools
import jarvis.tools.live_info

__all__ = [
    "ToolDefinition",
    "ToolRegistry",
    "default_registry",
    "PermissionLevel",
    "SafetyViolationError",
]
