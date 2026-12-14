"""Small Groq client (OpenAI-compatible HTTP API) with retries, rate-limit back-off,
model fallback and per-call usage logging. No SDK needed."""
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.groq.com/openai/v1/chat/completions"
ANSWER_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]


def api_key():
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GROQ_API_KEY not set (environment variable or .env file)")


class LLMError(RuntimeError):
    pass


def chat(messages, models=None, max_tokens=700, temperature=0.0, json_mode=False, retries=4, timeout=90):
    """Call the first model that works. Returns dict(text, model, latency_s, prompt_tokens, completion_tokens)."""
    models = models or ANSWER_MODELS
    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    last = None
    for model in models:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        for attempt in range(retries):
            t0 = time.time()
            try:
                r = requests.post(URL, headers=headers, json=body, timeout=timeout)
            except requests.RequestException as e:
                last = f"{model}: {type(e).__name__}"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                d = r.json()
                u = d.get("usage", {})
                return {"text": d["choices"][0]["message"].get("content") or "", "model": model,
                        "latency_s": round(time.time() - t0, 3),
                        "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}
            last = f"{model}: HTTP {r.status_code} {r.text[:200]}"
            if r.status_code == 429:
                wait = float(r.headers.get("retry-after", 0) or 0) or 5 * (attempt + 1)
                if wait > 60:            # daily quota hit: move to the next model
                    break
                time.sleep(wait)
            elif r.status_code >= 500:
                time.sleep(3 * (attempt + 1))
            else:
                break                    # 4xx other than 429: this model won't work, try the next
    raise LLMError(last or "no model available")


def chat_json(messages, **kw):
    out = chat(messages, json_mode=True, **kw)
    try:
        out["json"] = json.loads(out["text"])
    except json.JSONDecodeError:
        s, e = out["text"].find("{"), out["text"].rfind("}")
        out["json"] = json.loads(out["text"][s:e + 1]) if s >= 0 else {}
    return out
