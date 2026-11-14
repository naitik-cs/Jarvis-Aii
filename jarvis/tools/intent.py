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
    "weather": [
        "what is the weather",
        "whats the weather",
        "what's the weather",
        "how is the weather",
        "hows the weather",
        "weather today",
        "weather forecast",
        "check weather",
        "current weather",
        "is it raining",
        "will it rain",
    ],
    "headlines": [
        "todays headlines",
        "today's headlines",
        "what are the headlines",
        "top headlines",
        "latest headlines",
        "news headlines",
        "current headlines",
        "todays news",
        "today's news",
        "top news",
        "latest news",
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

    # 4. Calculator: Percentages, Unit Conversions, and Arithmetic
    # 4a. Percentage query (e.g. 'what is 18 percent of 2450', '18% of 2450')
    pct_match = re.search(
        r"^(?:please\s+)?(?:what\s+is\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)$",
        clean_lower,
    )
    if pct_match:
        expr = f"{pct_match.group(1)}% of {pct_match.group(2)}"
        logger.info(f"Fast path match: calculate percentage ('{expr}')")
        return FastPathDecision(tool_name="calculate", arguments={"expression": expr})

    # 4b. Unit conversion query (e.g. 'convert 10 miles to km', '10 miles in km')
    conv_match = re.search(
        r"^(?:please\s+)?(?:convert\s+)?(\d+(?:\.\d+)?)\s*([a-zA-Z/°]+)\s+(?:to|in|into)\s+([a-zA-Z/°]+)$",
        clean_lower,
    )
    if conv_match:
        logger.info(f"Fast path match: calculate unit conversion ('{clean_lower}')")
        return FastPathDecision(tool_name="calculate", arguments={"expression": clean_lower})

    # 4c. Arithmetic expressions (e.g. 'calculate 15 * 8', 'what is 50 + 20')
    calc_match = re.search(
        r"^(?:please\s+)?(?:calculate|solve|what\s+is)\s+((?:\(?\s*\d+(?:\.\d+)?\s*\)?\s*(?:[+\-*/^×÷]|plus|minus|times|divided\s+by)\s*)+(?:\(?\s*\d+(?:\.\d+)?\s*\)?))$",
        clean_lower,
    )
    if calc_match:
        expr = calc_match.group(1).strip()
        logger.info(f"Fast path match: calculate arithmetic ('{expr}')")
        return FastPathDecision(tool_name="calculate", arguments={"expression": expr})

    # 5. World Clock: 'time in <place>' (e.g. 'time in Tokyo', 'what time is it in London')
    world_time_match = re.match(
        r"^(?:please\s+)?(?:tell\s+me\s+)?(?:what\s+time\s+is\s+it|what(?:'s|s|\s+is)\s+(?:the\s+)?(?:current\s+)?time|(?:the\s+)?(?:current\s+)?time|clock)\s+(?:in|at|for)\s+([a-zA-Z\s.-]+)$",
        clean_lower,
    )
    if world_time_match:
        place = raw[world_time_match.start(1):world_time_match.end(1)].strip()
        place = re.sub(r"(?i)\s+(?:right\s+now|now|today|currently|please)$", "", place).strip()
        logger.info(f"Fast path match: get_time_in ('{place}')")
        return FastPathDecision(tool_name="get_time_in", arguments={"place": place})

    short_time_match = re.match(r"^(?:current\s+)?time\s+in\s+([a-zA-Z\s.-]+)$", clean_lower)
    if short_time_match:
        place = raw[short_time_match.start(1):short_time_match.end(1)].strip()
        place = re.sub(r"(?i)\s+(?:right\s+now|now|today|currently|please)$", "", place).strip()
        logger.info(f"Fast path match: get_time_in ('{place}')")
        return FastPathDecision(tool_name="get_time_in", arguments={"place": place})

    # 6. Weather: 'weather in <place>', 'what is the weather in Delhi', 'weather forecast'
    weather_match = re.match(
        r"^(?:please\s+)?(?:(?:what(?:'s|\s+is)|how(?:'s|\s+is))\s+(?:the\s+)?)?weather(?:\s+forecast)?(?:\s+like)?(?:\s+(?:in|at|for)\s+([a-zA-Z\s.-]+?))?(?:\s+(today|tomorrow|day\s+after\s+tomorrow))?$",
        clean_lower,
    )
    if weather_match and not clean_lower.startswith("who"):
        place = raw[weather_match.start(1):weather_match.end(1)].strip() if weather_match.group(1) else ""
        if place:
            place = re.sub(r"(?i)\s+(?:right\s+now|now|currently|please)$", "", place).strip()
        day = weather_match.group(2).strip() if weather_match.group(2) else "today"
        logger.info(f"Fast path match: get_weather (place='{place}', day='{day}')")
        return FastPathDecision(tool_name="get_weather", arguments={"place": place, "day": day})

    if clean_lower.startswith("weather in "):
        raw_place = raw[11:].strip()
        place = raw_place
        day = "today"
        if place.lower().endswith(" tomorrow"):
            place = place[:-9].strip()
            day = "tomorrow"
        elif place.lower().endswith(" today"):
            place = place[:-6].strip()
        place = re.sub(r"(?i)\s+(?:right\s+now|now|currently|please)$", "", place).strip()
        logger.info(f"Fast path match: get_weather (place='{place}', day='{day}')")
        return FastPathDecision(tool_name="get_weather", arguments={"place": place, "day": day})

    # 7. News Headlines: 'today's headlines', 'news headlines', 'headlines about technology'
    news_match = re.match(
        r"^(?:please\s+)?(?:what\s+are\s+)?(?:today'?s\s+|the\s+|current\s+|latest\s+|top\s+)?(?:headlines|news|news\s+headlines)(?:\s+(?:about|on|regarding)\s+(.+))?$",
        clean_lower,
    )
    if news_match and ("headline" in clean_lower or "news" in clean_lower):
        topic = raw[news_match.start(1):news_match.end(1)].strip() if news_match.group(1) else ""
        logger.info(f"Fast path match: get_headlines (topic='{topic}')")
        return FastPathDecision(tool_name="get_headlines", arguments={"topic": topic}, needs_llm_summary=True)

    # 8. Quick Facts (Wikipedia): 'who is Ada Lovelace', 'who was Albert Einstein', 'what is quantum computing'
    who_match = re.match(
        r"^(?:please\s+)?(?:who\s+(?:is|was)|tell\s+me\s+about)\s+([a-zA-Z0-9\s.-]+)$",
        clean_lower,
    )
    if who_match:
        topic = raw[who_match.start(1):who_match.end(1)].strip()
        t_words = topic.lower().split()
        if len(t_words) <= 4 and not any(w in t_words for w in ["first", "best", "last", "worst", "most", "moon", "president", "minister"]):
            logger.info(f"Fast path match: get_summary ('{topic}')")
            return FastPathDecision(tool_name="get_summary", arguments={"topic": topic})

    what_match = re.match(r"^(?:please\s+)?what\s+(?:is|was)\s+(.+)$", clean_lower)
    if what_match:
        topic = raw[what_match.start(1):what_match.end(1)].strip()
        t_words = topic.lower().split()
        non_wiki = [
            "time", "date", "battery", "cpu", "ram", "memory", "weather",
            "%", "percent", "+", "-", "*", "/", "first", "best", "last", "worst", "most",
            "further", "things", "your", "my", "this", "that"
        ]
        if len(t_words) <= 4 and not any(k in topic.lower() for k in non_wiki):
            logger.info(f"Fast path match: get_summary ('{topic}')")
            return FastPathDecision(tool_name="get_summary", arguments={"topic": topic})

    # 9. Short plain read-only requests: length must be <= 10 words
    if len(words) > 10:
        return None

    # Explanatory, comparative, or analytical questions must go to LLM
    if words[0] in ["why", "how", "explain", "describe", "what causes"] and words[:2] not in (["how", "much"], ["how", "is"]):
        return None

    # Check for place or timezone indicators (if not already handled by world clock/weather)
    if re.search(r"\b(in|at)\s+[a-z]+", clean_lower):
        return None
    if any(tz in clean_lower for tz in ["gmt", "utc", "timezone", "time zone", "est", "pst", "cst"]):
        return None

    # 10. Fuzzy match read-only targets (difflib)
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
        elif cat == "weather":
            return FastPathDecision(tool_name="get_weather", arguments={"place": "", "day": "today"})
        elif cat == "headlines":
            return FastPathDecision(tool_name="get_headlines", arguments={"topic": ""}, needs_llm_summary=True)

    return None


# Regex patterns identifying clear user intents for specific tool categories (for LLM schema exposure)
INTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "time": re.compile(
        r"\b(time|date|day of the week|what day|today'?s date|clock|current time)\b",
        re.IGNORECASE,
    ),
    "weather": re.compile(
        r"\b(weather|temperature|forecast|rain|rainy|sunny|humid|humidity|climate)\b",
        re.IGNORECASE,
    ),
    "news": re.compile(
        r"\b(headline|headlines|news|current events|breaking news)\b",
        re.IGNORECASE,
    ),
    "calc": re.compile(
        r"\b(calculate|solve)\b|\b\d+\s*(?:%|percent)\s+of\b|\bconvert\s+\d+\b",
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
    "weather": ["get_weather"],
    "news": ["get_headlines"],
    "calc": ["calculate"],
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
