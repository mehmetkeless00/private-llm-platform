"""Use the official OpenAI SDK against our private service: only base_url changes."""

import os

from openai import OpenAI

# The SDK sends this as `Authorization: Bearer <key>`.
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["API_KEY"])

response = client.chat.completions.create(
    model="llama3.2:3b",
    messages=[
        {"role": "system", "content": "You are a helpful real-estate assistant. Be brief."},
        {"role": "user", "content": "What should I check before renting a flat?"},
    ],
    max_tokens=100,
)
print(response.choices[0].message.content)
print("usage:", response.usage)

print("\n--- streaming ---")
stream = client.chat.completions.create(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": "Name three rooms in a house."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
