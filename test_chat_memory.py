
from test_chat_sessions import create_session
from chatbot_service import chat_with_groq, get_chat_history


# Create a fresh conversation
session_id = create_session()

print("Session ID:", session_id)

# First question
question1 = "My Wi-Fi is not working in the library."

answer1 = chat_with_groq(session_id, question1)

print("\nSTUDENT:", question1)
print("\nFIXMYCAMPUS:", answer1)


# Follow-up question
question2 = "Which category should I select?"

answer2 = chat_with_groq(session_id, question2)

print("\nSTUDENT:", question2)
print("\nFIXMYCAMPUS:", answer2)


# Display saved history
print("\n========== COMPLETE CHAT HISTORY ==========")

history = get_chat_history(session_id)

for role, content in history:
    print(f"\n{role.upper()}: {content}")


# Verify that both conversations were stored
assert len(history) == 4

print("\nSUCCESS: Groq conversation history is persistent!")
