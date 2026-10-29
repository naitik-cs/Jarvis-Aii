"""
Persistent memory tools for JARVIS.
Allows safe storage and retrieval of user facts, preferences, and personal details in SQLite.
"""

from typing import Any

from jarvis.memory.memory_store import MemoryStore
from jarvis.tools.registry import default_registry
from jarvis.tools.safety import PermissionLevel
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.tools.memory")


@default_registry.register(
    name="save_user_fact",
    description="Saves a personal fact, detail, or preference about the user (e.g. user_name, project preference) into persistent memory.",
    parameters={
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Identifier for the fact (e.g., 'user_name', 'favorite_editor').",
            },
            "value": {
                "type": "string",
                "description": "The fact or preference value to remember.",
            },
            "category": {
                "type": "string",
                "description": "Optional category (default: 'personal').",
                "default": "personal",
            },
        },
        "required": ["key", "value"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=False,
)
def save_user_fact(key: str, value: str, category: str = "personal") -> str:
    """Stores a user fact in SQLite memory."""
    clean_key = key.strip().lower()
    clean_val = value.strip()
    if not clean_key or not clean_val:
        return "Cannot save empty fact key or value."

    store = MemoryStore()
    store.save_fact(key=clean_key, value=clean_val, category=category)
    logger.info(f"Memory tool saved fact: {clean_key} = '{clean_val}'")
    return f"Successfully saved {clean_key} as '{clean_val}' in memory."


@default_registry.register(
    name="get_user_fact",
    description="Retrieves a stored fact or preference about the user from persistent memory by key.",
    parameters={
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "The identifier of the fact to retrieve (e.g., 'user_name').",
            },
        },
        "required": ["key"],
    },
    permission_level=PermissionLevel.ALLOW_AUTO,
    is_online=False,
)
def get_user_fact(key: str) -> str:
    """Retrieves a stored user fact from SQLite memory."""
    clean_key = key.strip().lower()
    store = MemoryStore()
    val = store.get_fact(clean_key)
    if val:
        return f"Stored {clean_key}: {val}"
    return f"No stored fact found for '{clean_key}'."
