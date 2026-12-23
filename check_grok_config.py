
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Load .env from the same folder as this Python file
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY", "").strip()

# Check key without exposing it
print("ENV file exists:", env_path.exists())
print("API key loaded:", bool(api_key))
print("API key length:", len(api_key))
print("Starts with gsk_:", api_key.startswith("gsk_"))

if not api_key:
    raise ValueError("GROQ_API_KEY was not loaded from .env")

client = Groq(api_key=api_key)

response = client.chat.completions.create(
    messages=[
        {"role": "user", "content": "Say Hello in one sentence."}
    ],
    model="llama-3.3-70b-versatile"
)

print("\nGroq response:")
print(response.choices[0].message.content)
