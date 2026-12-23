
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found!")

client = Groq(api_key=api_key)

# Initial system instructions
messages = [
    {
        "role": "system",
        "content": """
        You are FixMyCampus, a helpful campus assistant.

        Never invent website URLs or application features.
        Answer politely and clearly.
        If information is unavailable, say so.
        """
    }
]

# First student question
question1 = "How can I report a Wi-Fi issue?"

messages.append({
    "role": "user",
    "content": question1
})

response1 = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=messages,
    temperature=0.5,
    max_tokens=300
)

answer1 = response1.choices[0].message.content

print("\nStudent:", question1)
print("\nFixMyCampus:", answer1)

# Save assistant response in conversation history
messages.append({
    "role": "assistant",
    "content": answer1
})

# Second student question
question2 = "What category should I select?"

messages.append({
    "role": "user",
    "content": question2
})

response2 = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=messages,
    temperature=0.5,
    max_tokens=300
)

answer2 = response2.choices[0].message.content

print("\nStudent:", question2)
print("\nFixMyCampus:", answer2)
