"""
SQLite Database connection and schema manager for JARVIS memory.
Utilizes Python's standard library sqlite3 with WAL journal mode for high reliability.
"""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from typing import Generator

from config import settings
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.memory.db")

_SCHEMA_SQL = """
-- Table for persisting user facts, preferences, and long-term memory
CREATE TABLE IF NOT EXISTS user_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT UNIQUE NOT NULL,
    value TEXT NOT NULL,
    category TEXT DEFAULT 'general',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index on fact key for rapid lookup
CREATE INDEX IF NOT EXISTS idx_user_facts_key ON user_facts(key);

-- Table for conversation history and audit logging
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index on session_id for fast session retrieval
CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id);
"""


class DatabaseManager:
    """
    Thread-safe connection manager for the local JARVIS SQLite database.
    Supports persistent disk storage and in-memory test databases.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        raw_path = db_path if db_path is not None else settings.db_path
        self._is_in_memory = str(raw_path) == ":memory:"
        self.db_path = ":memory:" if self._is_in_memory else Path(raw_path)

        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None

        if self._is_in_memory:
            # Maintain a persistent connection for in-memory mode so schema survives across calls
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row

        self._init_db()

    def _init_db(self) -> None:
        """Initializes database schema and enables Write-Ahead Logging (WAL) for disk databases."""
        if not self._is_in_memory and isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        with self.get_connection() as conn:
            # Enable WAL mode for concurrent read/write stability on disk
            if not self._is_in_memory:
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
            logger.debug(f"Database initialized at {self.db_path}")

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager yielding an isolated, row-factory enabled SQLite connection.
        """
        with self._lock:
            if self._is_in_memory and self._memory_conn is not None:
                yield self._memory_conn
            else:
                conn = sqlite3.connect(
                    str(self.db_path),
                    timeout=10.0,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                try:
                    yield conn
                finally:
                    conn.close()

    def close(self) -> None:
        """Closes memory connection if open."""
        with self._lock:
            if self._memory_conn is not None:
                try:
                    self._memory_conn.close()
                except Exception:
                    pass
                self._memory_conn = None
