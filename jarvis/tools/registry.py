"""
Tool registry and allowlist dispatcher for JARVIS.
Enforces that only explicitly registered tools can execute,
validating arguments and routing through safety confirmation gates.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from config import settings
from jarvis.tools.safety import (
    PermissionLevel,
    SafetyViolationError,
    assert_safe_argument,
    default_console_confirmation_handler,
)
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.registry")


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and execution handler for an allowlisted tool."""
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    permission_level: PermissionLevel
    is_online: bool = False


class ToolRegistry:
    """
    Central allowlist and execution engine for JARVIS tools.
    Hardcodes safety checks in application code.
    """

    def __init__(self, is_offline: bool | None = None, enable_web_search: bool | None = None) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._is_offline = is_offline
        self._enable_web_search = enable_web_search

    @property
    def is_offline(self) -> bool:
        if self._is_offline is not None:
            return self._is_offline
        return settings.is_offline()

    @is_offline.setter
    def is_offline(self, value: bool | None) -> None:
        self._is_offline = value

    @property
    def enable_web_search(self) -> bool:
        if self._enable_web_search is not None:
            return self._enable_web_search
        return settings.enable_web_search

    @enable_web_search.setter
    def enable_web_search(self, value: bool | None) -> None:
        self._enable_web_search = value

    @property
    def registered_tools(self) -> list[str]:
        """Returns a list of all registered tool names."""
        return sorted(self._tools.keys())

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        permission_level: PermissionLevel = PermissionLevel.ALLOW_AUTO,
        is_online: bool = False,
    ) -> Callable[[Callable[..., str]], Callable[..., str]]:
        """
        Decorator to register a tool in the allowlist.
        """
        def decorator(func: Callable[..., str]) -> Callable[..., str]:
            tool_def = ToolDefinition(
                name=name.strip().lower(),
                description=description.strip(),
                parameters=parameters,
                handler=func,
                permission_level=permission_level,
                is_online=is_online,
            )
            self._tools[tool_def.name] = tool_def
            logger.debug(f"Registered tool: {tool_def.name} (Permission: {permission_level.value}, Online: {is_online})")
            return func
        return decorator

    def get_tool(self, name: str) -> ToolDefinition | None:
        """Retrieves a tool definition by name."""
        return self._tools.get(name.strip().lower())

    def get_tool_schemas_for_llm(self, tool_names: list[str] | set[str] | None = None) -> list[dict[str, Any]]:
        """
        Returns JSON schema definitions for registered tools, formatted for LLM function calling.
        Explicitly excludes get_user_fact (facts already injected in system prompt)
        and enforces offline/web search restrictions.
        """
        schemas = []
        filter_names = {n.strip().lower() for n in tool_names} if tool_names is not None else None

        for tool in self._tools.values():
            # Exclude get_user_fact from LLM schemas
            if tool.name == "get_user_fact":
                continue

            if filter_names is not None and tool.name not in filter_names:
                continue

            # Exclude online tools if running in offline mode
            if tool.is_online and self.is_offline:
                continue

            # Exclude web search if web search is disabled
            if tool.name == "web_search" and not self.enable_web_search:
                continue

            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
        return schemas

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        confirmation_handler: Callable[[str], bool] | None = None,
    ) -> str:
        """
        Validates and executes an allowlisted tool.

        Args:
            tool_name: Name of the registered tool.
            arguments: Dictionary of keyword arguments for the tool.
            confirmation_handler: Optional callback to obtain user confirmation for consequential actions.

        Returns:
            String output from tool execution or error message.

        Raises:
            SafetyViolationError: If tool is not allowlisted or argument injection is detected.
        """
        clean_name = tool_name.strip().lower()
        tool = self._tools.get(clean_name)

        # 1. Hard Allowlist Check
        if tool is None:
            msg = (
                f"Security Violation: Tool '{tool_name}' is not in the approved allowlist. "
                f"Approved tools: {self.registered_tools}"
            )
            logger.error(msg)
            raise SafetyViolationError(msg)

        args = arguments or {}

        # 2. Argument Safety Inspection
        for k, v in args.items():
            assert_safe_argument(k, v)

        # 3. Privacy Policy Check (Offline vs Online & Web Search Flag)
        if tool.is_online and self.is_offline:
            msg = (
                f"Tool '{tool.name}' requires internet connectivity and is disabled "
                "because JARVIS is operating in offline mode."
            )
            logger.warning(msg)
            return msg

        if clean_name == "web_search" and not self.enable_web_search:
            msg = "Web search is disabled in configuration (ENABLE_WEB_SEARCH=false)."
            logger.warning(msg)
            return msg

        # 4. Consequential Action Confirmation Gate
        if tool.permission_level == PermissionLevel.REQUIRE_USER_CONFIRMATION:
            if settings.require_confirmation_for_actions:
                handler = confirmation_handler or default_console_confirmation_handler
                desc = f"Action: Execute '{tool.name}' with arguments {args}"
                confirmed = handler(desc)
                if not confirmed:
                    return f"Action cancelled: Execution of '{tool.name}' was not confirmed by user."

        # 5. Execute Handler
        try:
            logger.info(f"Executing tool '{tool.name}' with arguments: {args}")
            return tool.handler(**args)
        except SafetyViolationError:
            raise
        except Exception as e:
            msg = f"Error executing tool '{tool.name}': {e}"
            logger.error(msg)
            return msg


# Global singleton registry
default_registry = ToolRegistry()
