"""
Unit and integration test suite for Live Information Tool Pack:
- get_weather
- get_time_in
- get_headlines
- get_summary
- calculate
Verifies success with mocked HTTP, service failures (5s timeout), unknown locations,
offline-mode refusal, safe calculator parsing (no eval), and intent routing.
"""

from datetime import datetime
import json
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from config import settings
from jarvis.tools.intent import get_matching_tool_names, resolve_fast_path
from jarvis.tools.live_info import (
    calculate,
    get_headlines,
    get_summary,
    get_time_in,
    get_weather,
)
from jarvis.tools.registry import default_registry
from jarvis.tools.system_control import get_system_time


class TestLiveInfoWeather(unittest.TestCase):
    """Tests for get_weather with Open-Meteo geocoding and forecast."""

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_weather_success(self, mock_get_json):
        # 1. Geocoding mock
        mock_get_json.side_effect = [
            {
                "results": [
                    {
                        "name": "Delhi",
                        "latitude": 28.6139,
                        "longitude": 77.2090,
                        "timezone": "Asia/Kolkata",
                        "country": "India",
                    }
                ]
            },
            # 2. Forecast mock
            {
                "current": {
                    "temperature_2m": 25.0,
                    "weather_code": 0,
                },
                "daily": {
                    "time": ["2026-11-14", "2026-11-15", "2026-11-16"],
                    "weather_code": [0, 1, 2],
                    "temperature_2m_max": [31.0, 29.0, 28.0],
                    "temperature_2m_min": [18.0, 17.0, 16.0],
                    "precipitation_probability_max": [5, 10, 0],
                },
            },
        ]

        result = get_weather(place="Delhi", day="today")
        self.assertIn("In Delhi, it is currently 25°C with clear sky", result)
        self.assertIn("high of 31°C", result)
        self.assertIn("low of 18°C", result)
        self.assertIn("5% chance of rain", result)

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_weather_default_home_city(self, mock_get_json):
        mock_get_json.side_effect = [
            {
                "results": [
                    {
                        "name": "Alwar",
                        "latitude": 27.553,
                        "longitude": 76.6346,
                        "timezone": "Asia/Kolkata",
                        "country": "India",
                    }
                ]
            },
            {
                "current": {"temperature_2m": 21.0, "weather_code": 1},
                "daily": {
                    "time": ["2026-11-14"],
                    "weather_code": [1],
                    "temperature_2m_max": [30.0],
                    "temperature_2m_min": [17.0],
                    "precipitation_probability_max": [0],
                },
            },
        ]

        result = get_weather(place="")
        self.assertIn("In Alwar", result)
        self.assertIn("21°C", result)

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_weather_unknown_place(self, mock_get_json):
        mock_get_json.return_value = {"results": []}
        result = get_weather(place="NonexistentFictionalCity999")
        self.assertIn("could not find location coordinates", result)

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_weather_service_failure(self, mock_get_json):
        mock_get_json.side_effect = urllib.error.URLError("Connection timed out")
        result = get_weather(place="Delhi")
        self.assertIn("Weather service is currently unavailable", result)

    def test_get_weather_offline_refusal(self):
        default_registry.is_offline = True
        try:
            res = default_registry.execute("get_weather", {"place": "Delhi"})
            self.assertIn("requires internet connectivity", res)
            self.assertIn("offline mode", res)
        finally:
            default_registry.is_offline = False


class TestLiveInfoWorldClock(unittest.TestCase):
    """Tests for get_time_in with geocoded timezone and Day-Month-Year date format."""

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_time_in_success(self, mock_get_json):
        mock_get_json.return_value = {
            "results": [
                {
                    "name": "Tokyo",
                    "latitude": 35.6895,
                    "longitude": 139.6917,
                    "timezone": "Asia/Tokyo",
                    "country": "Japan",
                }
            ]
        }

        result = get_time_in(place="Tokyo")
        self.assertIn("In Tokyo, it is", result)
        # Verify day-month-year order (e.g. 15 November 2026 or 14 November 2026)
        self.assertRegex(result, r"\b\d{1,2}\s+[A-Z][a-z]+\s+\d{4}\b")

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_time_in_unknown_place(self, mock_get_json):
        mock_get_json.return_value = {"results": []}
        result = get_time_in(place="ImaginaryAtlantis")
        self.assertIn("could not locate 'ImaginaryAtlantis'", result)

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_time_in_service_failure(self, mock_get_json):
        mock_get_json.side_effect = Exception("HTTP 500 error")
        result = get_time_in(place="Tokyo")
        self.assertIn("World clock service is currently unavailable", result)

    def test_get_time_in_offline_refusal(self):
        default_registry.is_offline = True
        try:
            res = default_registry.execute("get_time_in", {"place": "London"})
            self.assertIn("requires internet connectivity", res)
            self.assertIn("offline mode", res)
        finally:
            default_registry.is_offline = False


class TestLiveInfoHeadlines(unittest.TestCase):
    """Tests for get_headlines reading Google News RSS."""

    @patch("urllib.request.urlopen")
    def test_get_headlines_success(self, mock_urlopen):
        mock_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
            <channel>
                <title>Google News</title>
                <item>
                    <title>Major AI Breakthrough Announced - Reuters</title>
                    <source>Reuters</source>
                </item>
                <item>
                    <title>Global Market Update - Bloomberg</title>
                    <source>Bloomberg</source>
                </item>
                <item>
                    <title>Space Probe Lands Safely - BBC</title>
                    <source>BBC</source>
                </item>
            </channel>
        </rss>
        """
        mock_resp = MagicMock()
        mock_resp.read.return_value = mock_xml
        mock_urlopen.return_value.__enter__.return_value = mock_resp

        result = get_headlines()
        self.assertIn("Major AI Breakthrough Announced (Source: Reuters)", result)
        self.assertIn("Global Market Update (Source: Bloomberg)", result)
        self.assertIn("Space Probe Lands Safely (Source: BBC)", result)

    @patch("urllib.request.urlopen")
    def test_get_headlines_service_failure(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.URLError("Network timed out")
        result = get_headlines()
        self.assertIn("News service is currently unavailable", result)

    def test_get_headlines_offline_refusal(self):
        default_registry.is_offline = True
        try:
            res = default_registry.execute("get_headlines", {})
            self.assertIn("requires internet connectivity", res)
            self.assertIn("offline mode", res)
        finally:
            default_registry.is_offline = False


class TestLiveInfoSummary(unittest.TestCase):
    """Tests for get_summary using Wikipedia REST summary API."""

    @patch("jarvis.tools.live_info._http_get_json")
    def test_get_summary_success(self, mock_get_json):
        mock_get_json.return_value = {
            "title": "Ada Lovelace",
            "extract": "Augusta Ada King, Countess of Lovelace was an English mathematician. She is known for her work on the mechanical computer.",
        }

        result = get_summary("Ada Lovelace")
        self.assertIn("According to Wikipedia,", result)
        self.assertIn("Augusta Ada King", result)
        self.assertIn("English mathematician", result)

    @patch("jarvis.tools.live_info._http_get_json")
    @patch("jarvis.tools.registry.ToolRegistry.execute")
    def test_get_summary_fallback_to_web_search_on_404(self, mock_registry_execute, mock_get_json):
        mock_get_json.side_effect = urllib.error.HTTPError(
            url="https://en.wikipedia.org/api/rest_v1/page/summary/unknown_entity",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=None,
        )
        mock_registry_execute.return_value = "Web search result summary for unknown_entity"

        result = get_summary("unknown_entity")
        mock_registry_execute.assert_called_once_with("web_search", {"query": "unknown_entity"})
        self.assertEqual(result, "Web search result summary for unknown_entity")

    def test_get_summary_offline_refusal(self):
        default_registry.is_offline = True
        try:
            res = default_registry.execute("get_summary", {"topic": "Alan Turing"})
            self.assertIn("requires internet connectivity", res)
            self.assertIn("offline mode", res)
        finally:
            default_registry.is_offline = False


class TestLiveInfoCalculator(unittest.TestCase):
    """Tests for safe calculate() tool (arithmetic, percentages, unit conversions)."""

    def test_calculate_percentage(self):
        self.assertEqual(calculate("18 percent of 2450"), "18% of 2450 is 441.")
        self.assertEqual(calculate("18% of 2450"), "18% of 2450 is 441.")
        self.assertEqual(calculate("what is 25 percent of 200"), "25% of 200 is 50.")

    def test_calculate_unit_conversions(self):
        res_km = calculate("convert 10 miles to km")
        self.assertIn("10 miles is equal to 16.09 km.", res_km)

        res_lbs = calculate("5 kg in pounds")
        self.assertIn("5 kg is equal to 11.02 pounds.", res_lbs)

        res_temp = calculate("100 fahrenheit to celsius")
        self.assertIn("100 fahrenheit is equal to 37.78 celsius.", res_temp)

    def test_calculate_arithmetic(self):
        self.assertEqual(calculate("50 + 20"), "50 + 20 equals 70.")
        self.assertEqual(calculate("15 * 8"), "15 * 8 equals 120.")
        self.assertEqual(calculate("(12 + 8) / 4"), "(12 + 8) / 4 equals 5.")
        self.assertEqual(calculate("2 ^ 8"), "2 ^ 8 equals 256.")

    def test_calculate_zero_division(self):
        self.assertEqual(calculate("10 / 0"), "Division by zero is undefined.")

    def test_calculate_works_offline(self):
        default_registry.is_offline = True
        try:
            res = default_registry.execute("calculate", {"expression": "25 * 4"})
            self.assertEqual(res, "25 * 4 equals 100.")
        finally:
            default_registry.is_offline = False

    def test_calculate_security_no_eval(self):
        # Malicious expressions must never execute or crash
        res = calculate("__import__('os').system('dir')")
        self.assertIn("I could not calculate that expression", res)


class TestIntentRoutingAndDates(unittest.TestCase):
    """Tests intent router fast path and Day-Month-Year date formatting."""

    def test_intent_routing_weather(self):
        dec = resolve_fast_path("what's the weather in Delhi")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.tool_name, "get_weather")
        self.assertEqual(dec.arguments.get("place"), "Delhi")

    def test_intent_routing_time_in_place(self):
        dec = resolve_fast_path("time in Tokyo")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.tool_name, "get_time_in")
        self.assertEqual(dec.arguments.get("place"), "Tokyo")

    def test_intent_routing_headlines(self):
        dec = resolve_fast_path("today's headlines")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.tool_name, "get_headlines")
        self.assertTrue(dec.needs_llm_summary)

    def test_intent_routing_quick_facts(self):
        dec = resolve_fast_path("who is Ada Lovelace")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.tool_name, "get_summary")
        self.assertEqual(dec.arguments.get("topic"), "Ada Lovelace")

    def test_intent_routing_calculator_percentage(self):
        dec = resolve_fast_path("what is 18 percent of 2450")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.tool_name, "calculate")
        self.assertIn("18% of 2450", dec.arguments.get("expression", ""))

    def test_system_time_date_order(self):
        # Validates day-month-year order in get_system_time()
        time_res = get_system_time()
        self.assertIn("The current system time is", time_res)
        # Matches Day Month Year (e.g. 14 November 2026)
        self.assertRegex(time_res, r"\b\d{1,2}\s+[A-Z][a-z]+\s+\d{4}\b")


if __name__ == "__main__":
    unittest.main()
