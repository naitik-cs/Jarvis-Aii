"""
Intent matcher and fast-path executor for selective LLM tool schema exposure
and low-latency direct command execution.

Provides:
1. Fast-path matching for unambiguous commands (time, metrics, app launch, volume, web search)
   to eliminate unnecessary LLM calls and avoid hallucinations.
2. Read-only intent tolerance for small recognition errors using fuzzy matching (difflib).
3. Selective LLM tool schema filtering when commands require LLM reasoning.
"""

from dataclasses import dataclass
import difflib
import re
from typing import Any

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.intent")

# Pre-approved application keys (aligned with jarvis.tools.system_control.APPROVED_APPLICATIONS)
APPROVED_APP_KEYS: set[str] = {
    "notepad",
    "calculator",
    "calc",
    "vscode",
    "code",
    "browser",
    "edge",
    "explorer",
    "paint",
}


@dataclass
class FastPathDecision:
    """Represents a direct fast-path tool execution decision without prior LLM call."""
    tool_name: str
    arguments: dict[str, Any]
    response_filter: str | None = None  # None, 'battery', 'cpu', 'memory'
    needs_llm_summary: bool = False


# Canonical target phrases for read-only intent fuzzy matching
READONLY_TARGETS: dict[str, list[str]] = {
    "time": [
        "what time is it",
        "whats the time",
        "what is the time",
        "current time",
        "tell me the time",
        "what date is it",
        "what is the date",
        "whats the date",
        "what is today's date",
        "todays date",
        "today date",
        "what day is it",
        "what day of the week",
        "current date",
    ],
    "battery": [
        "what is the battery level",
        "whats the battery level",
        "battery level",
        "battery status",
        "check battery",
        "how much battery",
        "battery percentage",
        "battery percent",
        "battery life",
    ],
    "cpu": [
        "what is the cpu usage",
        "whats the cpu usage",
        "cpu usage",
        "check cpu",
        "how much cpu",
        "cpu utilization",
        "processor usage",
    ],
    "memory": [
        "what is the memory usage",
        "whats the memory usage",
        "memory usage",
        "ram usage",
        "check ram",
        "check memory",
        "how much ram",
        "how much memory",
        "ram available",
    ],
    "metrics": [
        "what are the system metrics",
        "system metrics",
        "system stats",
        "system status",
        "resource usage",
        "hardware status",
        "performance stats",
    ],
}


def filter_system_metrics(output: str, category: str | None) -> str:
    """
    Extracts only the portion of get_system_metrics that was specifically asked about.
    If category is None or unclear, returns the complete metrics output string.
    """
    if not category:
        return output

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", output) if s.strip()]
    cat_lower = category.lower()

    if cat_lower == "battery":
        for s in sentences:
            if "battery" in s.lower():
                return s
    elif cat_lower == "cpu":
        for s in sentences:
            if "cpu" in s.lower():
                return s
    elif cat_lower == "memory":
        for s in sentences:
            if "ram" in s.lower() or "memory" in s.lower():
                return s

    return output


def _match_fuzzy_readonly(clean_lower: str, words: list[str]) -> tuple[str, float] | None:
    """
    Fuzzy-matches short read-only queries against canonical targets using difflib.
    Returns (category, score) or None.
    """
    best_cat: str | None = None
    best_ratio = 0.0

    for cat, phrases in READONLY_TARGETS.items():
        for phrase in phrases:
            ratio = difflib.SequenceMatcher(None, clean_lower, phrase).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_cat = cat

    # Special heuristic for phonetic battery misrecognitions (e.g. 'better' -> 'battery')
    if best_ratio < 0.75:
        for w in words:
            if difflib.SequenceMatcher(None, w, "battery").ratio() >= 0.75:
                if any(x in clean_lower for x in ["level", "status", "percent", "percentage", "life", "much", "whats", "what", "the"]):
                    best_cat = "battery"
                    best_ratio = 0.85
                    break

    if best_ratio >= 0.75 and best_cat:
        return best_cat, best_ratio

    return None


def resolve_fast_path(utterance: str) -> FastPathDecision | None:
    """
    Decides if an utterance matches an unambiguous fast-path command to execute directly
    without making a prior LLM call.

    Rules:
    - Only for short, plain requests (length <= 10 words). Anything longer or mentioning
      a place/timezone goes to LLM.
    - App launching and volume changes are strictly exact (NEVER fuzzy-matched).
    - Read-only queries (time, battery, CPU, memory) tolerate small recognition errors.
    - Web searches extract the search query and indicate needs_llm_summary=True.
    """
    raw = utterance.strip()
    if not raw:
        return None

    # Strip trailing punctuation for intent parsing
    clean_lower = re.sub(r"[?!.,]+$", "", raw.lower()).strip()
    words = clean_lower.split()
    if not words:
        return None

    # 1. App Launching: EXACT KEY MATCH ONLY in APPROVED_APP_KEYS (Never fuzzy match)
    app_match = re.match(r"^(?:please\s+)?(?:open|launch|start|run)\s+([a-z0-9_.-]+)$", clean_lower)
    if app_match:
        app_name = app_match.group(1).lower()
        if app_name in APPROVED_APP_KEYS:
            logger.info(f"Fast path match: launch_approved_app ('{app_name}')")
            return FastPathDecision(
                tool_name="launch_approved_app",
                arguments={"app_name": app_name},
            )
        return None

    # 2. Volume Adjustment: EXACT INTEGER 0-100 ONLY (Never fuzzy match)
    vol_match = re.match(
        r"^(?:please\s+)?(?:set|change|turn|adjust)\s+(?:the\s+)?(?:volume|sound(?:\s+level)?)\s+(?:to\s+)?(\d{1,3})(?:\s*%)?$",
        clean_lower,
    )
    if vol_match:
        vol_level = int(vol_match.group(1))
        if 0 <= vol_level <= 100:
            logger.info(f"Fast path match: set_system_volume ({vol_level}%)")
            return FastPathDecision(
                tool_name="set_system_volume",
                arguments={"volume_percent": vol_level},
            )
        return None

    # 3. Web Search: 'search the web/online for X'
    search_match = re.match(
        r"^(?:please\s+)?(?:search\s+(?:the\s+)?(?:web|online|internet)\s+(?:for\s+)?|search\s+for\s+|search\s+online\s+for\s+|look\s+up\s+online\s+)(.+)$",
        clean_lower,
    )
    if search_match:
        query = search_match.group(1).strip()
        if query:
            logger.info(f"Fast path match: web_search ('{query}')")
            return FastPathDecision(
                tool_name="web_search",
                arguments={"query": query},
                needs_llm_summary=True,
            )

    # 4. Short plain read-only requests: length must be <= 10 words
    if len(words) > 10:
        return None

    # Explanatory, comparative, or analytical questions must go to LLM
    if words[0] in ["why", "how", "explain", "describe", "who", "what causes"] and words[:2] != ["how", "much"]:
        return None

    # Check for place or timezone indicators (e.g. 'what time is it in Tokyo' -> goes to LLM)
    if re.search(r"\b(in|at)\s+[a-z]+", clean_lower):
        return None
    if any(tz in clean_lower for tz in ["gmt", "utc", "timezone", "time zone", "est", "pst", "cst", "tokyo", "london", "paris", "york"]):
        return None

    # 5. Fuzzy match read-only targets (difflib)
    fuzzy_match = _match_fuzzy_readonly(clean_lower, words)
    if fuzzy_match:
        cat, score = fuzzy_match
        logger.info(f"Fast path fuzzy match for '{raw}': category '{cat}' (score={score:.2f})")
        if cat == "time":
            return FastPathDecision(tool_name="get_system_time", arguments={})
        elif cat in ("battery", "cpu", "memory"):
            return FastPathDecision(
                tool_name="get_system_metrics",
                arguments={},
                response_filter=cat,
            )
        elif cat == "metrics":
            return FastPathDecision(
                tool_name="get_system_metrics",
                arguments={},
                response_filter=None,
            )

    return None


# Regex patterns identifying clear user intents for specific tool categories (for LLM schema exposure)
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

    # 1. Check if fast path matches
    fp = resolve_fast_path(clean_text)
    if fp:
        matched_tools.add(fp.tool_name)

    # 2. Check regex patterns
    for intent_name, pattern in INTENT_PATTERNS.items():
        if pattern.search(clean_text):
            tools = INTENT_TOOL_MAPPING.get(intent_name, [])
            matched_tools.update(tools)
            logger.debug(f"Utterance matched intent '{intent_name}' -> tools {tools}")

    # Explicitly ensure get_user_fact is never included in tool schemas sent to LLM
    matched_tools.discard("get_user_fact")

    return sorted(matched_tools)
