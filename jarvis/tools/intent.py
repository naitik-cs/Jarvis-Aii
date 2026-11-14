"""
Intent matcher for selective LLM tool schema exposure.
Prevents small local LLMs (such as Llama 3.2) from hallucinating tool executions
on general conversational utterances by only exposing tool schemas when the user's
prompt clearly expresses a corresponding intent.
"""

import re
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.intent")

# Regex patterns identifying clear user intents for specific tool categories
INTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "time": re.compile(
        r"\b(time|date|day of the week|what day|today'?s date|clock|current time)\b",
        re.IGNORECASE,
    ),
    "metrics": re.compile(
        r"\b(cpu|ram|memory|battery|system metrics|system stats|resource usage|performance|hardware)\b",
        re.IGNORECASE,
    ),
    "launch": re.compile(
        r"\b(open|launch|start|run)\s+(notepad|calculator|calc|vscode|code|browser|edge|explorer|paint|app|application|program)\b"
        r"|\b(open|launch|start|run)\b.*\b(notepad|calculator|calc|vscode|code|browser|edge|explorer|paint)\b",
        re.IGNORECASE,
    ),
    "volume": re.compile(
        r"\b(volume|sound level|mute|unmute|louder|quieter|turn (up|down) the (volume|sound)|audio level)\b",
        re.IGNORECASE,
    ),
    "search": re.compile(
        r"\b(search|search for|look up|lookup|find online|search the web|search online|google|duckduckgo)\b",
        re.IGNORECASE,
    ),
    "remember": re.compile(
        r"\b(remember|save that|keep in mind|store that|don'?t forget|my name is)\b",
        re.IGNORECASE,
    ),
}

INTENT_TOOL_MAPPING: dict[str, list[str]] = {
    "time": ["get_system_time"],
    "metrics": ["get_system_metrics"],
    "launch": ["launch_approved_app"],
    "volume": ["set_system_volume"],
    "search": ["web_search"],
    "remember": ["save_user_fact"],
}


def get_matching_tool_names(utterance: str) -> list[str]:
    """
    Analyzes an utterance and returns the allowlisted tool names corresponding to detected intents.
    If no approved intent pattern matches, returns an empty list to avoid tool hallucination.
    Note: 'get_user_fact' is intentionally excluded because facts are already in the system prompt.
    """
    clean_text = utterance.strip()
    if not clean_text:
        return []

    matched_tools: set[str] = set()
    for intent_name, pattern in INTENT_PATTERNS.items():
        if pattern.search(clean_text):
            tools = INTENT_TOOL_MAPPING.get(intent_name, [])
            matched_tools.update(tools)
            logger.debug(f"Utterance matched intent '{intent_name}' -> tools {tools}")

    # Explicitly ensure get_user_fact is never included in tool schemas sent to LLM
    matched_tools.discard("get_user_fact")

    return sorted(matched_tools)
