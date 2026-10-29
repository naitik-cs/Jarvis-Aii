"""
Persistent memory storage repository for JARVIS.
Handles structured user facts, personal preferences, and session conversation turns.
"""

from pathlib import Path
from typing import Any

from jarvis.memory.db import DatabaseManager
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.memory.store")


class MemoryStore:
    """
    CRUD repository for persistent user facts and conversation history.
    """

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self.db = db_manager or DatabaseManager()

    # -------------------------------------------------------------------------
    # User Facts / Long-Term Memory
    # -------------------------------------------------------------------------

    def save_fact(self, key: str, value: str, category: str = "general") -> None:
        """
        Stores or updates a persistent user fact (upsert).

        Args:
            key: Unique identifier for the fact (e.g. 'user_name', 'favorite_editor').
            value: Fact content string.
            category: Optional classification tag.
        """
        clean_key = key.strip().lower()
        clean_value = value.strip()

        sql = """
        INSERT INTO user_facts (key, value, category, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            category = excluded.category,
            updated_at = CURRENT_TIMESTAMP;
        """

        with self.db.get_connection() as conn:
            conn.execute(sql, (clean_key, clean_value, category.strip().lower()))
            conn.commit()

        logger.info(f"Saved fact: {clean_key} = '{clean_value}' ({category})")

    def get_fact(self, key: str) -> str | None:
        """Retrieves a specific fact value by its key."""
        clean_key = key.strip().lower()
        sql = "SELECT value FROM user_facts WHERE key = ?;"

        with self.db.get_connection() as conn:
            cursor = conn.execute(sql, (clean_key,))
            row = cursor.fetchone()
            return row["value"] if row else None

    def get_all_facts(self, category: str | None = None) -> dict[str, str]:
        """
        Retrieves all stored facts as a key-value dictionary, optionally filtered by category.
        """
        if category:
            sql = "SELECT key, value FROM user_facts WHERE category = ? ORDER BY key ASC;"
            params = (category.strip().lower(),)
        else:
            sql = "SELECT key, value FROM user_facts ORDER BY key ASC;"
            params = ()

        facts: dict[str, str] = {}
        with self.db.get_connection() as conn:
            cursor = conn.execute(sql, params)
            for row in cursor.fetchall():
                facts[row["key"]] = row["value"]
        return facts

    def format_facts_for_prompt(self) -> list[str]:
        """
        Returns a formatted list of fact strings suitable for prompt context injection.
        Example: ['user_name: Naitik', 'theme: dark mode']
        """
        facts = self.get_all_facts()
        return [f"{k}: {v}" for k, v in facts.items()]

    def delete_fact(self, key: str) -> bool:
        """Deletes a fact by key. Returns True if a record was removed."""
        clean_key = key.strip().lower()
        sql = "DELETE FROM user_facts WHERE key = ?;"

        with self.db.get_connection() as conn:
            cursor = conn.execute(sql, (clean_key,))
            conn.commit()
            deleted = cursor.rowcount > 0

        if deleted:
            logger.info(f"Deleted fact: {clean_key}")
        return deleted

    def clear_all_facts(self) -> None:
        """Removes all stored user facts."""
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM user_facts;")
            conn.commit()
        logger.info("Cleared all user facts from memory.")

    # -------------------------------------------------------------------------
    # Conversation History / Turns
    # -------------------------------------------------------------------------

    def save_turn(self, session_id: str, role: str, content: str) -> None:
        """Appends a conversational turn to the database."""
        sql = """
        INSERT INTO conversations (session_id, role, content)
        VALUES (?, ?, ?);
        """
        with self.db.get_connection() as conn:
            conn.execute(sql, (session_id.strip(), role.strip().lower(), content.strip()))
            conn.commit()

    def get_session_turns(self, session_id: str, limit: int = 10) -> list[dict[str, str]]:
        """
        Retrieves the most recent conversational turns for a session in chronological order.
        """
        sql = """
        SELECT role, content FROM (
            SELECT id, role, content
            FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        ) ORDER BY id ASC;
        """
        turns: list[dict[str, str]] = []
        with self.db.get_connection() as conn:
            cursor = conn.execute(sql, (session_id.strip(), limit))
            for row in cursor.fetchall():
                turns.append({"role": row["role"], "content": row["content"]})
        return turns

    def clear_session(self, session_id: str) -> None:
        """Deletes all conversation history for a specific session."""
        sql = "DELETE FROM conversations WHERE session_id = ?;"
        with self.db.get_connection() as conn:
            conn.execute(sql, (session_id.strip(),))
            conn.commit()
        logger.info(f"Cleared session history for {session_id}")
