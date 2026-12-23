
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from chatbot_service import (
    chat_with_groq,
    get_chat_history
)


# =====================================
# DATABASE CONFIGURATION
# =====================================

DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"

router = APIRouter(
    prefix="/chat",
    tags=["Chatbot"]
)


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


# =====================================
# INITIALIZE CHAT TABLES
# =====================================

def initialize_chat_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY (session_id)
                REFERENCES chat_sessions(session_id)
                ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_chat_messages_session
            ON chat_messages(session_id, message_id)
        """)


# =====================================
# REQUEST MODELS
# =====================================

class ChatMessageRequest(BaseModel):

    session_id: str = Field(min_length=1)

    message: str = Field(
        min_length=1,
        max_length=2000
    )


# =====================================
# 1. CREATE CHAT SESSION
# POST /chat/sessions
# =====================================

@router.post("/sessions", status_code=201)
def create_chat_session():

    session_id = str(uuid.uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO chat_sessions
            (session_id, created_at)
            VALUES (?, ?)
            """,
            (session_id, created_at)
        )

    return {
        "message": "Chat session created successfully",
        "session_id": session_id
    }


# =====================================
# 2. SEND MESSAGE TO GROQ
# POST /chat/message
# =====================================

@router.post("/message")
def send_chat_message(request: ChatMessageRequest):

    try:

        answer = chat_with_groq(
            request.session_id,
            request.message
        )

        return {
            "session_id": request.session_id,
            "user_message": request.message,
            "assistant_response": answer
        }

    except ValueError as error:

        message = str(error)

        if message == "Chat session not found.":
            raise HTTPException(
                status_code=404,
                detail=message
            )

        raise HTTPException(
            status_code=422,
            detail=message
        )

    except Exception as error:

        print("Chatbot service error:", error)

        raise HTTPException(
            status_code=502,
            detail="The AI assistant is temporarily unavailable."
        )


# =====================================
# 3. GET CONVERSATION HISTORY
# GET /chat/sessions/{session_id}/messages
# =====================================

@router.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):

    with get_connection() as connection:

        session = connection.execute(
            """
            SELECT session_id
            FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,)
        ).fetchone()

        if session is None:

            raise HTTPException(
                status_code=404,
                detail="Chat session not found."
            )

        messages = connection.execute(
            """
            SELECT
                message_id,
                role,
                content,
                created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY message_id ASC
            """,
            (session_id,)
        ).fetchall()

    return {
        "session_id": session_id,
        "total_messages": len(messages),
        "messages": [
            dict(message) for message in messages
        ]
    }
