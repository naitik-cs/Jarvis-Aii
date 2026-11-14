"""
Live Information Tool Pack for JARVIS:
1. Weather (get_weather): Open-Meteo geocoding and forecast with rain probability & Celsius.
2. World Clock (get_time_in): Open-Meteo geocoding + Python zoneinfo with Day-Month-Year formatting.
3. News Headlines (get_headlines): Standard library RSS parser with top India & topic feeds.
4. Quick Facts (get_summary): Wikipedia REST summary endpoint with fallback to web_search.
5. Calculator (calculate): Safe AST math, percentages, and unit conversions (100% offline, zero eval).

All online tools enforce HTTPS-only, 5s timeout, strict host allowlists, and offline refusal.
"""

import ast
from datetime import datetime, timedelta
import json
import math
import operator
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zoneinfo

from config import settings
from jarvis.tools.registry import default_registry
from jarvis.tools.safety import (
    PermissionLevel,
    assert_allowed_outbound_url,
    assert_safe_argument,
)
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.live_info")

_USER_AGENT = "JARVIS-Voice-Assistant/1.0 (Windows; Python 3.14)"
_DEFAULT_TIMEOUT_S = 5.0

# WMO Weather interpretation codes (WW)
_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def _http_get_json(url: str, timeout: float = _DEFAULT_TIMEOUT_S) -> dict:
    """Performs an allowlisted HTTPS GET request returning parsed JSON."""
    assert_allowed_outbound_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        raw_data = resp.read().decode(charset, errors="replace")
        return json.loads(raw_data)


def _geocode_place(place_name: str) -> dict | None:
    """Geocodes a place name to coordinates and timezone via Open-Meteo Geocoding API."""
    clean_place = place_name.strip()
    if not clean_place:
        return None

    query = urllib.parse.quote(clean_place)
    url = f"https://geocoding-api.open-meteo.com/v1/search?name={query}&count=1&language=en&format=json"

    try:
        data = _http_get_json(url)
        results = data.get("results")
        if results and len(results) > 0:
            return results[0]
        return None
    except Exception as e:
        logger.warning(f"Geocoding failed for '{place_name}': {e}")
        raise


# ==============================================================================
# 1. Weather Tool (get_weather)
# ==============================================================================

@default_registry.register(
    name="get_weather",
    description="Gets current weather conditions and 3-day forecast in Celsius with rain chance.",
    parameters={
        "type": "object",
        "properties": {
            "place": {
                "type": "string",
                "description": "City or location name. Defaults to HOME_CITY if empty.",
            },
            "day": {
                "type": "string",
                "description": "Forecast day: 'today', 'tomorrow', or a day name. Defaults to 'today'.",
            },
        },
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=True,
)
def get_weather(place: str = "", day: str = "today") -> str:
    """
    Fetches real-time weather and forecast using Open-Meteo.
    Speaks a templated sentence in Celsius with conditions and rain chance.
    """
    assert_safe_argument("place", place)
    assert_safe_argument("day", day)

    target_place = place.strip() if place and place.strip() else settings.home_city
    day_target = (day or "today").strip().lower()

    try:
        geo = _geocode_place(target_place)
    except Exception as e:
        logger.error(f"Weather geocoding error for '{target_place}': {e}")
        return "Weather service is currently unavailable. Please try again later."

    if not geo:
        return f"I could not find location coordinates for '{target_place}'."

    lat = geo["latitude"]
    lon = geo["longitude"]
    tz = geo.get("timezone", "auto")
    resolved_name = geo.get("name", target_place)

    forecast_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
        f"&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
        f"&timezone={urllib.parse.quote(tz)}&forecast_days=4"
    )

    try:
        data = _http_get_json(forecast_url)
    except Exception as e:
        logger.error(f"Weather forecast query failed for '{resolved_name}': {e}")
        return "Weather forecast service is currently unavailable. Please try again later."

    current = data.get("current", {})
    daily = data.get("daily", {})

    daily_times = daily.get("time", [])
    daily_codes = daily.get("weather_code", [])
    daily_max = daily.get("temperature_2m_max", [])
    daily_min = daily.get("temperature_2m_min", [])
    daily_rain = daily.get("precipitation_probability_max", [])

    # Index 0 = today, Index 1 = tomorrow, Index 2 = day after tomorrow
    target_idx = 0
    if "tomorrow" in day_target:
        target_idx = 1
    elif any(d in day_target for d in ["after tomorrow", "next"]):
        target_idx = 2

    if target_idx >= len(daily_times):
        target_idx = 0

    code = daily_codes[target_idx] if target_idx < len(daily_codes) else 0
    cond = _WMO_WEATHER_CODES.get(code, "fair")
    high = round(daily_max[target_idx]) if target_idx < len(daily_max) else "N/A"
    low = round(daily_min[target_idx]) if target_idx < len(daily_min) else "N/A"
    rain_chance = daily_rain[target_idx] if target_idx < len(daily_rain) else 0

    if target_idx == 0:
        curr_temp = round(current.get("temperature_2m", 0))
        curr_code = current.get("weather_code", code)
        curr_cond = _WMO_WEATHER_CODES.get(curr_code, cond)
        return (
            f"In {resolved_name}, it is currently {curr_temp}°C with {curr_cond}. "
            f"Today's forecast has a high of {high}°C, a low of {low}°C, and a {rain_chance}% chance of rain."
        )
    else:
        # Date in day-month-year order
        try:
            d_obj = datetime.strptime(daily_times[target_idx], "%Y-%m-%d")
            d_formatted = d_obj.strftime("%d %B %Y")
        except Exception:
            d_formatted = daily_times[target_idx]

        day_label = "tomorrow" if target_idx == 1 else d_obj.strftime("%A")
        return (
            f"The forecast for {day_label} ({d_formatted}) in {resolved_name} is {cond} "
            f"with a high of {high}°C, a low of {low}°C, and a {rain_chance}% chance of rain."
        )


# ==============================================================================
# 2. World Clock Tool (get_time_in)
# ==============================================================================

@default_registry.register(
    name="get_time_in",
    description="Gets the current date and local time for any world city or timezone.",
    parameters={
        "type": "object",
        "properties": {
            "place": {
                "type": "string",
                "description": "City or country name (e.g. Tokyo, London, New York).",
            },
        },
        "required": ["place"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=True,
)
def get_time_in(place: str) -> str:
    """
    Resolves the timezone of any world location via Open-Meteo geocoding and
    calculates exact local time using Python zoneinfo.
    Formats dates in Day-Month-Year order.
    """
    assert_safe_argument("place", place)
    clean_place = place.strip()
    if not clean_place:
        return "Please specify a city or location to check the time."

    try:
        geo = _geocode_place(clean_place)
    except Exception as e:
        logger.error(f"World clock geocoding error for '{clean_place}': {e}")
        return "World clock service is currently unavailable. Please try again later."

    if not geo:
        return f"I could not locate '{clean_place}' to check its time."

    tz_name = geo.get("timezone")
    resolved_name = geo.get("name", clean_place)
    if not tz_name:
        return f"No timezone information is available for '{resolved_name}'."

    try:
        zi = zoneinfo.ZoneInfo(tz_name)
        now_local = datetime.now(zi)
    except Exception as e:
        logger.error(f"ZoneInfo lookup failed for timezone '{tz_name}': {e}")
        return f"Timezone data for '{tz_name}' is currently unavailable."

    # Format date strictly in Day-Month-Year order
    date_str = now_local.strftime("%A, %d %B %Y at %I:%M %p")
    return f"In {resolved_name}, it is {date_str}."


# ==============================================================================
# 3. News Headlines Tool (get_headlines)
# ==============================================================================

@default_registry.register(
    name="get_headlines",
    description="Fetches the latest top news headlines with sources from RSS feeds.",
    parameters={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Optional news topic or keyword (e.g. technology, business, sports).",
            },
        },
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=True,
)
def get_headlines(topic: str = "") -> str:
    """
    Parses Google News RSS for India top headlines or specific topics using the standard library.
    Returns 3 to 5 headlines with source attribution.
    """
    assert_safe_argument("topic", topic)
    clean_topic = topic.strip()

    if clean_topic:
        feed_url = settings.news_topic_feed_url.format(topic=urllib.parse.quote(clean_topic))
    else:
        feed_url = settings.news_feed_url

    try:
        assert_allowed_outbound_url(feed_url)
        req = urllib.request.Request(feed_url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=_DEFAULT_TIMEOUT_S) as resp:
            content = resp.read()
    except Exception as e:
        logger.error(f"News RSS feed request failed for '{feed_url}': {e}")
        return "News service is currently unavailable. Please try again later."

    try:
        root = ET.fromstring(content)
        items = root.findall(".//item")
    except Exception as e:
        logger.error(f"Failed to parse news RSS XML: {e}")
        return "Unable to parse current news headlines. Please try again later."

    if not items:
        topic_clause = f" for '{clean_topic}'" if clean_topic else ""
        return f"No recent headlines were found{topic_clause}."

    headlines: list[str] = []
    count = 0
    for item in items:
        title_el = item.find("title")
        if title_el is None or not title_el.text:
            continue
        full_title = title_el.text.strip()

        # Extract source attribution
        source_el = item.find("source")
        if source_el is not None and source_el.text:
            source = source_el.text.strip()
            # Clean headline title if it ends with " - Source"
            if full_title.endswith(f" - {source}"):
                headline_text = full_title[: -len(f" - {source}")].strip()
            else:
                headline_text = full_title
        elif " - " in full_title:
            parts = full_title.rsplit(" - ", 1)
            headline_text = parts[0].strip()
            source = parts[1].strip()
        else:
            headline_text = full_title
            source = "Google News"

        count += 1
        headlines.append(f"{count}. {headline_text} (Source: {source})")
        if count >= 5:
            break

    intro = f"Here are the top headlines{' regarding ' + clean_topic if clean_topic else ' from India'}:"
    return intro + "\n" + "\n".join(headlines)


# ==============================================================================
# 4. Quick Facts Tool (get_summary)
# ==============================================================================

@default_registry.register(
    name="get_summary",
    description="Queries Wikipedia REST API for concise summaries of people, places, and concepts.",
    parameters={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Topic, person, or entity to look up (e.g. Ada Lovelace, Black hole).",
            },
        },
        "required": ["topic"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=True,
)
def get_summary(topic: str) -> str:
    """
    Fetches Wikipedia REST summary endpoint. Speaks the first 2 sentences.
    If no Wikipedia page matches (404), falls back to DuckDuckGo web_search.
    """
    assert_safe_argument("topic", topic)
    clean_topic = topic.strip()
    if not clean_topic:
        return "Please specify a topic or person to look up."

    encoded_title = urllib.parse.quote(clean_topic.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"

    try:
        data = _http_get_json(url)
        extract = data.get("extract", "").strip()
        if extract:
            # Extract first two sentences
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", extract) if s.strip()]
            summary = " ".join(sentences[:2])
            return f"According to Wikipedia, {summary}"
    except urllib.error.HTTPError as he:
        if he.code == 404:
            logger.info(f"Wikipedia summary not found (404) for '{clean_topic}'. Falling back to web_search.")
            try:
                # Fallback to web search
                return default_registry.execute("web_search", {"query": clean_topic})
            except Exception as e:
                logger.warning(f"Web search fallback failed for '{clean_topic}': {e}")
                return f"I could not find information about '{clean_topic}' on Wikipedia."
        logger.error(f"Wikipedia HTTP error for '{clean_topic}': {he}")
        return "Quick facts service is currently unavailable. Please try again later."
    except Exception as e:
        logger.error(f"Wikipedia summary query error for '{clean_topic}': {e}")
        return "Quick facts service is currently unavailable. Please try again later."

    # Fallback to web search if extract was empty
    try:
        return default_registry.execute("web_search", {"query": clean_topic})
    except Exception:
        return f"I could not find an encyclopedic entry for '{clean_topic}'."


# ==============================================================================
# 5. Calculator Tool (calculate) - 100% Local & Safe
# ==============================================================================

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_UNIT_CONVERSIONS = {
    # Length
    ("km", "miles"): lambda x: x * 0.621371,
    ("miles", "km"): lambda x: x / 0.621371,
    ("meters", "feet"): lambda x: x * 3.28084,
    ("feet", "meters"): lambda x: x / 3.28084,
    ("cm", "inches"): lambda x: x / 2.54,
    ("inches", "cm"): lambda x: x * 2.54,
    # Weight
    ("kg", "pounds"): lambda x: x * 2.20462,
    ("pounds", "kg"): lambda x: x / 2.20462,
    ("lbs", "kg"): lambda x: x / 2.20462,
    ("kg", "lbs"): lambda x: x * 2.20462,
    ("grams", "ounces"): lambda x: x / 28.3495,
    ("ounces", "grams"): lambda x: x * 28.3495,
    # Temperature
    ("celsius", "fahrenheit"): lambda x: (x * 9 / 5) + 32,
    ("fahrenheit", "celsius"): lambda x: (x - 32) * 5 / 9,
    # Speed & Volume
    ("km/h", "mph"): lambda x: x * 0.621371,
    ("mph", "km/h"): lambda x: x / 0.621371,
    ("liters", "gallons"): lambda x: x * 0.264172,
    ("gallons", "liters"): lambda x: x / 0.264172,
}

_UNIT_ALIASES = {
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "mile": "miles", "meter": "meters", "metre": "meters", "metres": "meters",
    "foot": "feet", "inch": "inches", "centimeter": "cm", "centimeters": "cm",
    "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "pound": "pounds", "lb": "pounds", "gram": "grams", "ounce": "ounces",
    "c": "celsius", "f": "fahrenheit", "deg c": "celsius", "deg f": "fahrenheit",
    "liter": "liters", "litre": "liters", "gallon": "gallons",
}


def _safe_eval_ast(node: ast.AST) -> float:
    """Recursively evaluates safe mathematical AST expressions without eval()."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("Non-numeric literal in expression")
    elif isinstance(node, ast.BinOp):
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"Unsupported mathematical operator: {op_type}")
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division by zero")
        if op_type == ast.Pow and (abs(right) > 100 or abs(left) > 1000):
            raise ValueError("Exponent too large")
        return _SAFE_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        operand = _safe_eval_ast(node.operand)
        op_type = type(node.op)
        if op_type not in _SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type}")
        return _SAFE_OPERATORS[op_type](operand)
    else:
        raise ValueError(f"Unsafe AST expression node: {type(node).__name__}")


@default_registry.register(
    name="calculate",
    description="Performs arithmetic, percentages, and unit conversions safely without code execution.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression, percentage, or unit conversion query.",
            },
        },
        "required": ["expression"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=False,  # 100% Local / Safe offline
)
def calculate(expression: str) -> str:
    """
    Evaluates math, percentages (e.g. '18 percent of 2450'), and unit conversions
    using a secure AST parser. Never invokes eval().
    """
    assert_safe_argument("expression", expression)
    clean_expr = expression.strip()
    if not clean_expr:
        return "Please provide a mathematical expression or conversion to calculate."

    expr_lower = clean_expr.lower()

    # 1. Percentage check: e.g. "18 percent of 2450" or "18% of 2450"
    pct_match = re.search(
        r"^(?:what\s+is\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)$",
        expr_lower,
    )
    if pct_match:
        pct = float(pct_match.group(1))
        val = float(pct_match.group(2))
        res = (pct / 100.0) * val
        formatted_res = f"{res:g}"
        formatted_val = f"{val:g}"
        return f"{pct:g}% of {formatted_val} is {formatted_res}."

    # 2. Unit conversion check: e.g. "10 miles to km" or "convert 5 kg in pounds"
    conv_match = re.search(
        r"^(?:convert\s+)?(\d+(?:\.\d+)?)\s*([a-zA-Z/°\s]+?)\s+(?:to|in|into)\s+([a-zA-Z/°\s]+)$",
        expr_lower,
    )
    if conv_match:
        num = float(conv_match.group(1))
        unit_from = conv_match.group(2).strip().replace("°", "")
        unit_to = conv_match.group(3).strip().replace("°", "")

        u1 = _UNIT_ALIASES.get(unit_from, unit_from)
        u2 = _UNIT_ALIASES.get(unit_to, unit_to)

        conv_fn = _UNIT_CONVERSIONS.get((u1, u2))
        if conv_fn:
            converted = conv_fn(num)
            return f"{num:g} {unit_from} is equal to {converted:.2f} {unit_to}."

    # 3. Standard arithmetic AST evaluation
    # Replace common verbal or visual operators
    calc_str = expr_lower
    calc_str = re.sub(r"^(?:what\s+is|calculate|solve)\s+", "", calc_str).strip()
    calc_str = calc_str.replace("×", "*").replace("x", "*").replace("÷", "/")
    calc_str = calc_str.replace("^", "**")
    calc_str = re.sub(r"\s+plus\s+", "+", calc_str)
    calc_str = re.sub(r"\s+minus\s+", "-", calc_str)
    calc_str = re.sub(r"\s+times\s+", "*", calc_str)
    calc_str = re.sub(r"\s+divided\s+by\s+", "/", calc_str)

    try:
        parsed = ast.parse(calc_str, mode="eval")
        result = _safe_eval_ast(parsed)
        if math.isnan(result) or math.isinf(result):
            return "The mathematical result is undefined."

        # Format integer vs float
        if result.is_integer():
            res_str = str(int(result))
        else:
            res_str = f"{result:.4f}".rstrip("0").rstrip(".")

        return f"{clean_expr} equals {res_str}."
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except Exception as e:
        logger.debug(f"Calculation failed for '{clean_expr}': {e}")
        return "I could not calculate that expression. Please check the mathematical input."
