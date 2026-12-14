"""Check that your Groq API key works. Reads GROQ_API_KEY from the .env file in the project folder.

    python scripts/test_groq.py
"""
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]


def load_key():
    env = ROOT / ".env"
    if not env.exists():
        sys.exit(f"No .env file found at {env}")
    for line in env.read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith("GROQ_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
            if key.startswith("gsk_"):
                return key
            sys.exit("GROQ_API_KEY is in .env but doesn't start with gsk_ - check you pasted the whole key.")
    sys.exit("No GROQ_API_KEY line in .env")


def main():
    key = load_key()
    h = {"Authorization": f"Bearer {key}"}
    r = requests.get("https://api.groq.com/openai/v1/models", headers=h, timeout=30)
    if r.status_code == 401:
        sys.exit("Key rejected (401). Create a new key at console.groq.com/keys and paste it again.")
    r.raise_for_status()
    available = {m["id"] for m in r.json()["data"]}
    model = next((m for m in PREFERRED if m in available), None)
    print(f"Key works. {len(available)} models available.")
    if model is None:
        sys.exit("None of the expected models are available; send me this list: " + ", ".join(sorted(available)))
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=h, timeout=60, json={
        "model": model, "max_tokens": 60,
        "messages": [{"role": "user", "content": "In one sentence: what does the Reserve Bank of India do?"}]})
    r.raise_for_status()
    print(f"Model used: {model}")
    print("Reply:", r.json()["choices"][0]["message"]["content"].strip())


if __name__ == "__main__":
    main()
