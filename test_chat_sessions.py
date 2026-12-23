
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone


DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def create_session():
    """Create a unique chatbot conversation."""

    session_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO chat_sessions (session_id, created_at)
            VALUES (?, ?)
            """,
            (session_id, created_at)
        )

    return session_id


def save_message(session_id, role, content):
    """Save a user or assistant message."""

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role")

    if not content or not content.strip():
        raise ValueError("Message content cannot be empty")

    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO chat_messages
            (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content.strip(), created_at)
        )

    print(f"{role.capitalize()} message saved!")


def get_chat_history(session_id):
    """Retrieve messages belonging to one session."""

    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY message_id ASC
            """,
            (session_id,)
        )

        return cursor.fetchall()


if __name__ == "__main__":

    # Create two independent conversations
    session_a = create_session()
    session_b = create_session()

    print("\n========== SESSION CREATED ==========")
    print("Session A:", session_a)
    print("Session B:", session_b)

    # Add messages to Session A
    save_message(
        session_a,
        "user",
        "My Wi-Fi is not working."
    )

    save_message(
        session_a,
        "assistant",
        "Is the issue occurring in a particular location?"
    )

    # Add messages to Session B
    save_message(
        session_b,
        "user",
        "How can I report a broken classroom fan?"
    )

    save_message(
        session_b,
        "assistant",
        "You can use the campus complaint system to report it."
    )

    # Retrieve Session A history
    print("\n========== SESSION A HISTORY ==========")

    history_a = get_chat_history(session_a)

    for role, content in history_a:
        print(f"{role.upper()}: {content}")

    # Retrieve Session B history
    print("\n========== SESSION B HISTORY ==========")

    history_b = get_chat_history(session_b)

    for role, content in history_b:
        print(f"{role.upper()}: {content}")

    # Verify session isolation
    assert len(history_a) == 2
    assert len(history_b) == 2

    print("\nSUCCESS: Both sessions are isolated!")
