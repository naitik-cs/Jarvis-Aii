"""
Context and Memory manager for JARVIS.
Bridges SQLite persistent user facts, session history windowing,
and LLM prompt assembly.
"""

from collections import deque
import threading
from typing import Any
import uuid

from jarvis.llm.prompts import build_chat_messages
from jarvis.memory.extractor import extract_name_declaration
from jarvis.memory.memory_store import MemoryStore
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.llm.context")


class ContextManager:
    """
    Manages conversational context:
    - Injects long-term user facts into the system prompt.
    - Maintains a short-term sliding turn window in memory and SQLite.
    """

    def __init__(
        self,
        memory_store: MemoryStore | None = None,
        session_id: str | None = None,
        history_window_size: int = 10,
    ) -> None:
        self.memory = memory_store or MemoryStore()
        self.session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"
        self.history_window_size = history_window_size

        self._lock = threading.Lock()
        # In-memory sliding window for low latency
        self._history: deque[dict[str, str]] = deque(maxlen=history_window_size)

        # Restore existing turns for this session if any exist
        existing_turns = self.memory.get_session_turns(self.session_id, limit=history_window_size)
        for turn in existing_turns:
            self._history.append(turn)

    @property
    def history(self) -> list[dict[str, str]]:
        """Returns a snapshot copy of the current short-term conversation turns."""
        with self._lock:
            return list(self._history)

    def add_user_turn(self, content: str) -> None:
        """Records a user utterance to memory."""
        clean = content.strip()
        if not clean:
            return

        with self._lock:
            turn = {"role": "user", "content": clean}
            self._history.append(turn)

        self.memory.save_turn(self.session_id, role="user", content=clean)

    def add_assistant_turn(self, content: str) -> None:
        """Records an assistant response to memory."""
        clean = content.strip()
        if not clean:
            return

        with self._lock:
            turn = {"role": "assistant", "content": clean}
            self._history.append(turn)

        self.memory.save_turn(self.session_id, role="assistant", content=clean)

    def build_prompt_messages(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """
        Builds the complete message array for Ollama chat.
        Injects remembered facts and recent conversation turns.
        """
        clean_prompt = user_prompt.strip()

        # Inspect prompt for explicit user facts (e.g. name declarations)
        detected_name = extract_name_declaration(clean_prompt)
        if detected_name:
            self.remember("user_name", detected_name, category="personal")
            logger.info(f"ContextManager learned and stored user name: '{detected_name}'")

        # Retrieve all user facts from long-term memory
        facts = self.memory.format_facts_for_prompt()

        with self._lock:
            current_history = list(self._history)

        return build_chat_messages(
            user_prompt=clean_prompt,
            history=current_history,
            system_prompt=system_prompt,
            user_facts=facts,
        )

    def remember(self, key: str, value: str, category: str = "general") -> None:
        """Saves a permanent fact about the user or preferences."""
        self.memory.save_fact(key=key, value=value, category=category)

    def forget(self, key: str) -> bool:
        """Removes a permanent fact from memory."""
        return self.memory.delete_fact(key=key)

    def get_known_facts(self) -> dict[str, str]:
        """Returns all remembered facts."""
        return self.memory.get_all_facts()

    def reset_session(self) -> None:
        """Clears the short-term conversation window for the current session."""
        with self._lock:
            self._history.clear()
        self.memory.clear_session(self.session_id)
        logger.info(f"Reset conversational context for session {self.session_id}")
