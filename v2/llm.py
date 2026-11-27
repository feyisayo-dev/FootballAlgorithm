"""
llm.py - the ONE way this project talks to Groq.

Replaces four separate implementations (LangChain ChatGroq in bet/mapping/live_Scraper/parquet,
raw HTTP in groq_ticket_text, plus per-file retry and JSON-cleaning code).

    chat(messages)            -> str     retries on 429/5xx, strips Qwen <think> blocks
    ask(prompt, system=None)  -> str
    ask_json(prompt, ...)     -> dict | list   (tolerates ```json fences, <think>, chatter around the JSON)
    parse_json(text)          -> dict | list
    available()               -> bool    True when GROQ_API_KEY is set
"""
import json
import re
import time

import requests

from settings import GROQ_API_KEY, LLM_MODEL

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def available() -> bool:
    return bool(GROQ_API_KEY)


def chat(messages: list, temperature: float = 0.0, max_tokens: int = None,
         retries: int = 4, timeout: int = 90, model: str = None) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set (put it in .env or your environment)")
    body = {"model": model or LLM_MODEL, "messages": messages, "temperature": temperature}
    if max_tokens:
        body["max_tokens"] = max_tokens
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}

    for attempt in range(retries):
        try:
            resp = requests.post(GROQ_URL, headers=headers, json=body, timeout=timeout)
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(2 * 2 ** attempt)
                continue
            raise
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            wait = resp.headers.get("retry-after")
            time.sleep(float(wait) if wait and wait.replace(".", "", 1).isdigit() else 2 * 2 ** attempt)
            continue
        resp.raise_for_status()
        return _THINK.sub("", resp.json()["choices"][0]["message"]["content"]).strip()
    raise RuntimeError("Groq request failed after retries")


def ask(prompt: str, system: str = None, **kw) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return chat(messages, **kw)


def parse_json(text: str):
    """First JSON object/array in `text`, ignoring <think> blocks, code fences and surrounding prose."""
    s = _THINK.sub("", text or "").replace("```json", "").replace("```", "").strip()
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in LLM reply")
    i = min(starts)
    j = s.rfind("}" if s[i] == "{" else "]")
    if j < i:
        raise ValueError("unterminated JSON in LLM reply")
    return json.loads(s[i:j + 1])


def ask_json(prompt: str, system: str = None, **kw):
    return parse_json(ask(prompt, system=system, **kw))
