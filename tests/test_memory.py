"""
Unit test suite for JARVIS persistent SQLite memory and ContextManager.
Validates fact CRUD, conversation turns, cross-session persistence, and prompt injection.
"""

from pathlib import Path
import sys
import tempfile
import uuid

from jarvis.llm.context_manager import ContextManager
from jarvis.memory.db import DatabaseManager
from jarvis.memory.memory_store import MemoryStore
from jarvis.utils.logger import setup_logging


def test_database_schema_initialization() -> bool:
    """Verifies SQLite tables and indices are created properly."""
    print("-> [Unit Test] Verifying database schema initialization...")
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        db = DatabaseManager(tmp_path)
        with db.get_connection() as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = {row["name"] for row in cursor.fetchall()}
            assert "user_facts" in tables, "user_facts table missing"
            assert "conversations" in tables, "conversations table missing"
        print("   [PASS] Schema initialization verified.")
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


def test_facts_crud_operations() -> bool:
    """Verifies saving, updating, retrieving, and deleting persistent user facts."""
    print("-> [Unit Test] Verifying fact CRUD operations...")
    db = DatabaseManager(":memory:")
    store = MemoryStore(db)

    # 1. Create fact
    store.save_fact("user_name", "Naitik", category="personal")
    assert store.get_fact("user_name") == "Naitik"

    # 2. Update fact (upsert)
    store.save_fact("user_name", "Naitik Sharma", category="personal")
    assert store.get_fact("user_name") == "Naitik Sharma"

    # 3. Add more facts with categories
    store.save_fact("editor", "VS Code", category="dev")
    store.save_fact("theme", "dark", category="personal")

    # 4. Get all facts
    all_facts = store.get_all_facts()
    assert len(all_facts) == 3
    assert all_facts["editor"] == "VS Code"

    # 5. Filter by category
    personal = store.get_all_facts(category="personal")
    assert len(personal) == 2
    assert "editor" not in personal

    # 6. Format for prompt
    formatted = store.format_facts_for_prompt()
    assert any("user_name: Naitik Sharma" in f for f in formatted)

    # 7. Delete fact
    deleted = store.delete_fact("theme")
    assert deleted is True
    assert store.get_fact("theme") is None

    # 8. Clear all
    store.clear_all_facts()
    assert len(store.get_all_facts()) == 0

    print("   [PASS] Fact CRUD operations verified.")
    return True


def test_conversation_turns_logging() -> bool:
    """Verifies conversational turn logging and ordered retrieval."""
    print("-> [Unit Test] Verifying conversation turn logging...")
    db = DatabaseManager(":memory:")
    store = MemoryStore(db)
    session_id = "test_session_1"

    store.save_turn(session_id, role="user", content="Hello Jarvis")
    store.save_turn(session_id, role="assistant", content="Good morning, sir.")
    store.save_turn(session_id, role="user", content="What time is it?")

    turns = store.get_session_turns(session_id, limit=10)
    assert len(turns) == 3
    assert turns[0]["role"] == "user"
    assert turns[0]["content"] == "Hello Jarvis"
    assert turns[1]["role"] == "assistant"
    assert turns[2]["content"] == "What time is it?"

    # Clear session
    store.clear_session(session_id)
    assert len(store.get_session_turns(session_id)) == 0

    print("   [PASS] Conversation turns logging verified.")
    return True


def test_persistence_across_connections() -> bool:
    """Verifies that facts survive database disconnection (simulating restart)."""
    print("-> [Unit Test] Verifying data persistence across restarts...")
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_file = Path(tmp.name)

    try:
        # Step 1: Open store, write fact, close
        db1 = DatabaseManager(db_file)
        store1 = MemoryStore(db1)
        store1.save_fact("persistent_key", "persistent_value_123")
        del store1
        del db1

        # Step 2: Open new connection to same file, verify data intact
        db2 = DatabaseManager(db_file)
        store2 = MemoryStore(db2)
        fact_val = store2.get_fact("persistent_key")
        assert fact_val == "persistent_value_123", f"Expected 'persistent_value_123', got {fact_val}"

        print("   [PASS] Persistence verified across simulated process restart.")
        return True
    finally:
        db_file.unlink(missing_ok=True)


def test_context_manager_fact_injection() -> bool:
    """Verifies that ContextManager injects facts and history into prompt messages."""
    print("-> [Unit Test] Verifying ContextManager prompt assembly...")
    db = DatabaseManager(":memory:")
    store = MemoryStore(db)
    store.save_fact("user_name", "Naitik")
    store.save_fact("favorite_editor", "VS Code")

    ctx = ContextManager(memory_store=store, session_id="test_prompt_session", history_window_size=5)

    # 1. Add conversation turn
    ctx.add_user_turn("Hello Jarvis")
    ctx.add_assistant_turn("Greetings, Naitik.")

    # 2. Build prompt for next user query
    messages = ctx.build_prompt_messages(user_prompt="What is my editor?")

    # Verify system prompt has injected facts
    system_msg = messages[0]["content"]
    assert "KNOWN CONTEXT ABOUT USER:" in system_msg
    assert "user_name: Naitik" in system_msg
    assert "favorite_editor: VS Code" in system_msg

    # Verify history is preserved in message payload
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "Hello Jarvis"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "Greetings, Naitik."

    # Verify latest user query is last
    assert messages[3]["role"] == "user"
    assert messages[3]["content"] == "What is my editor?"

    print("   [PASS] ContextManager fact and turn injection verified.")
    return True


def test_sliding_window_history_truncation() -> bool:
    """Verifies that ContextManager truncates in-memory history to window size."""
    print("-> [Unit Test] Verifying sliding window truncation...")
    db = DatabaseManager(":memory:")
    ctx = ContextManager(memory_store=MemoryStore(db), history_window_size=3)

    for i in range(1, 6):
        ctx.add_user_turn(f"Turn {i}")

    # History window size is 3; must only have the last 3 turns
    assert len(ctx.history) == 3
    assert ctx.history[0]["content"] == "Turn 3"
    assert ctx.history[1]["content"] == "Turn 4"
    assert ctx.history[2]["content"] == "Turn 5"

    print("   [PASS] Sliding window truncation verified.")
    return True


def test_name_declaration_extraction() -> bool:
    """Verifies heuristic name extraction from user utterances."""
    print("-> [Unit Test] Verifying name extraction heuristics...")
    from jarvis.memory.extractor import extract_name_declaration

    test_cases = [
        ("My name is Naitik", "Naitik"),
        ("my name is naitik", "Naitik"),
        ("Hey Jarvis, my name is Naitik Sharma.", "Naitik Sharma"),
        ("Please call me Naitik", "Naitik"),
        ("I am Naitik", "Naitik"),
        ("Remember that my name is Naitik", "Naitik"),
        ("What is my name?", None),
        ("Who am I?", None),
        ("Is my name Naitik?", None),
        ("I am fine", None),
        ("I am ready", None),
        ("I am busy right now", None),
    ]

    for utterance, expected in test_cases:
        extracted = extract_name_declaration(utterance)
        assert extracted == expected, f"Failed for '{utterance}': got '{extracted}', expected '{expected}'"

    print("   [PASS] Name extraction heuristics verified across all positive and negative patterns.")
    return True


def test_automatic_name_learning_and_recall() -> bool:
    """Verifies that saying 'My name is Naitik' immediately stores the fact and injects it into context."""
    print("-> [Unit Test] Verifying automatic name learning and recall in ContextManager...")
    db = DatabaseManager(":memory:")
    store = MemoryStore(db)
    ctx = ContextManager(memory_store=store, session_id="test_learning_session")

    # Step 1: Query before name is known
    msgs_1 = ctx.build_prompt_messages("What is my name?")
    sys_1 = msgs_1[0]["content"]
    assert "user_name" not in sys_1, "user_name should not be in prompt before user shares it"

    # Step 2: User states their name
    msgs_2 = ctx.build_prompt_messages("My name is Naitik")
    # Immediate persistence check
    assert store.get_fact("user_name") == "Naitik", "Name must be stored in SQLite upon utterance"

    # Context check for this turn
    sys_2 = msgs_2[0]["content"]
    assert "KNOWN CONTEXT ABOUT USER:" in sys_2
    assert "user_name: Naitik" in sys_2

    # Step 3: Subsequent turn asking "What is my name?"
    msgs_3 = ctx.build_prompt_messages("What is my name?")
    sys_3 = msgs_3[0]["content"]
    assert "user_name: Naitik" in sys_3, "user_name must be present in context for 'What is my name?'"

    print("   [PASS] Automatic name learning and context recall verified.")
    return True


def test_memory_tools_execution() -> bool:
    """Verifies save_user_fact and get_user_fact tools in the registry."""
    print("-> [Unit Test] Verifying memory tools in registry...")
    from jarvis.tools.registry import default_registry
    import jarvis.tools.memory_tools

    assert "save_user_fact" in default_registry.registered_tools
    assert "get_user_fact" in default_registry.registered_tools

    save_res = default_registry.execute(
        "save_user_fact",
        {"key": "test_preference", "value": "Python 3.14", "category": "dev"},
    )
    assert "Successfully saved" in save_res

    get_res = default_registry.execute(
        "get_user_fact",
        {"key": "test_preference"},
    )
    assert "Python 3.14" in get_res

    print("   [PASS] Memory tools in registry executed successfully.")
    return True


def run_all_tests() -> bool:
    setup_logging(log_level="WARNING")
    print("=" * 70)
    print(" JARVIS Phase 5 Verification: Persistent SQLite Memory & Context")
    print("=" * 70)

    tests = [
        test_database_schema_initialization,
        test_facts_crud_operations,
        test_conversation_turns_logging,
        test_persistence_across_connections,
        test_context_manager_fact_injection,
        test_sliding_window_history_truncation,
        test_name_declaration_extraction,
        test_automatic_name_learning_and_recall,
        test_memory_tools_execution,
    ]

    all_passed = True
    for test_fn in tests:
        try:
            passed = test_fn()
            all_passed = all_passed and passed
        except Exception as e:
            print(f"   [FAIL] Test {test_fn.__name__} raised exception: {e}")
            all_passed = False

    print("=" * 70)
    if all_passed:
        print(" RESULT: Phase 5 automated test suite PASSED.")
    else:
        print(" RESULT: Phase 5 automated test suite FAILED.")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
