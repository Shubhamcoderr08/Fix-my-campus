
import sqlite3
from pathlib import Path

# Existing project database
DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"


def create_chat_tables():

    connection = sqlite3.connect(DB_PATH)

    # Enable foreign key relationships
    connection.execute("PRAGMA foreign_keys = ON")

    cursor = connection.cursor()

    # Table 1: Chat sessions
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        )
    """)

    # Table 2: Chat messages
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,

            FOREIGN KEY (session_id)
            REFERENCES chat_sessions(session_id)
            ON DELETE CASCADE
        )
    """)

    connection.commit()

    print("Chatbot database tables created successfully!")

    # Verify tables
    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name IN ('chat_sessions', 'chat_messages')
    """)

    tables = cursor.fetchall()

    print("\n========== CHATBOT TABLES ==========")

    for table in tables:
        print(table[0])

    connection.close()


if __name__ == "__main__":
    create_chat_tables()