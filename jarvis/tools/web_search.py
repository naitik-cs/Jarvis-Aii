"""
Optional keyless web search tool using DuckDuckGo.
Requires active internet connection. Blocked when running in offline mode.
"""

from typing import Any
import warnings

from duckduckgo_search import DDGS

from jarvis.tools.registry import default_registry
from jarvis.tools.safety import PermissionLevel
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.search")


@default_registry.register(
    name="web_search",
    description="Searches DuckDuckGo for real-time web information, news, and facts.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search keywords or question.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of snippet results to return (default: 3).",
                "default": 3,
            },
        },
        "required": ["query"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=True,
)
def web_search(query: str, max_results: int = 3) -> str:
    """
    Executes a keyless web search via DuckDuckGo and formats the result.
    """
    clean_query = query.strip()
    if not clean_query:
        return "Search query cannot be empty."

    logger.info(f"Executing DuckDuckGo web search for: '{clean_query}' (max_results={max_results})")

    try:
        results = []
        with warnings.catch_warnings():
            with DDGS() as ddgs:
                for r in ddgs.text(clean_query, max_results=max_results):
                    title = r.get("title", "").strip()
                    body = r.get("body", "").strip()
                    if body:
                        results.append(f"- {title}: {body}")

        if not results:
            return f"No search results found for '{clean_query}'."

        formatted = f"Web search results for '{clean_query}':\n" + "\n".join(results)
        return formatted

    except Exception as e:
        msg = f"Web search failed: {e}"
        logger.warning(msg)
        return f"Unable to perform web search at this time: {e}"
