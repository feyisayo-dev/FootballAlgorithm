import json
import re
import time

import requests

from settings import GROQ_API_KEY, LLM_MODEL

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
MAX_RETRY_WAIT_SEC = 20.0

_discovered_models_cache: dict[str, list[str]] = {}
last_model_used: str = None


def _get_keys() -> list[str]:
    if not GROQ_API_KEY:
        return []
    return [k.strip() for k in str(GROQ_API_KEY).split(",") if k.strip()]


def available() -> bool:
    return len(_get_keys()) > 0


def _discover_chat_models(api_key: str) -> list[str]:
    """Queries Groq /models for active text chat models enabled on this API key."""
    if api_key in _discovered_models_cache:
        return _discovered_models_cache[api_key]

    skip_substrings = (
        "whisper",
        "guard",
        "tts",
        "orpheus",
        "playai",
        "embed",
        "vision",
    )
    try:
        resp = requests.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        resp.raise_for_status()
        models = [
            m["id"]
            for m in resp.json().get("data", [])
            if m.get("active", True)
            and not any(bad in m["id"].lower() for bad in skip_substrings)
        ]
        # Prefer fast/general models first
        preferred_order = (
            "llama-3.3",
            "gpt-oss",
            "qwen",
            "llama-3.1",
            "llama3",
            "gemma",
            "mixtral",
        )
        models.sort(
            key=lambda mid: next(
                (i for i, p in enumerate(preferred_order) if p in mid.lower()), 99
            )
        )
        _discovered_models_cache[api_key] = models
        print(
            f"   [Groq] Discovered {len(models)} active chat model(s) on key: {models}",
            flush=True,
        )
        return models
    except Exception as exc:
        print(f"   [Groq] ⚠️ Could not list /models: {exc}", flush=True)
        return []


def chat(
    messages: list,
    temperature: float = 0.0,
    max_tokens: int = None,
    retries: int = 2,
    timeout: int = 25,
    model: str = None,
    json_mode: bool = False,
) -> str:
    global last_model_used
    keys = _get_keys()
    if not keys:
        raise RuntimeError(
            "GROQ_API_KEY is not set (put it in .env or your environment)"
        )

    primary_model = model or LLM_MODEL
    last_err = None

    for key_idx, api_key in enumerate(keys, 1):
        models_to_try = [primary_model]
        expanded = False
        idx = 0

        while idx < len(models_to_try):
            chosen_model = models_to_try[idx]
            idx += 1

            # Groq requires the word "json" in messages when response_format={"type": "json_object"}
            req_messages = [dict(m) for m in messages]
            if json_mode and not any(
                "json" in str(m.get("content", "")).lower() for m in req_messages
            ):
                req_messages.insert(
                    0,
                    {"role": "system", "content": "Respond strictly with valid JSON."},
                )

            body = {
                "model": chosen_model,
                "messages": req_messages,
                "temperature": temperature,
            }
            if max_tokens:
                # Give reasoning models extra headroom so internal reasoning doesn't truncate the JSON
                body["max_tokens"] = (
                    max(max_tokens, 2500)
                    if "gpt-oss" in chosen_model.lower()
                    else max_tokens
                )
            if json_mode:
                body["response_format"] = {"type": "json_object"}

            lower_m = chosen_model.lower()
            if "qwen" in lower_m:
                body["reasoning_effort"] = "none"
            elif "gpt-oss" in lower_m:
                body["reasoning_effort"] = "low"

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

            for attempt in range(1, retries + 1):
                t0 = time.time()
                print(
                    f"   [Groq] Key#{key_idx}/{len(keys)} | {chosen_model} | "
                    f"Attempt {attempt}/{retries} (timeout={timeout}s)...",
                    flush=True,
                )
                try:
                    resp = requests.post(
                        GROQ_URL, headers=headers, json=body, timeout=(10, timeout)
                    )
                except requests.Timeout as exc:
                    last_err = exc
                    print(
                        f"   [Groq] ⏰ Timed out after {time.time() - t0:.1f}s.",
                        flush=True,
                    )
                    if attempt < retries:
                        time.sleep(2)
                        continue
                    break
                except requests.RequestException as exc:
                    last_err = exc
                    print(f"   [Groq] ⚠️ Network error: {exc}", flush=True)
                    if attempt < retries:
                        time.sleep(2 * attempt)
                        continue
                    break

                elapsed = time.time() - t0

                # If Groq returns 400 (e.g. unsupported reasoning_effort or response_format conflict), strip & retry once
                if resp.status_code == 400:
                    print(
                        f"   [Groq] ⚠️ HTTP 400 ({resp.text[:180]}) -> retrying without optional format/reasoning flags...",
                        flush=True,
                    )
                    body.pop("reasoning_effort", None)
                    body.pop("response_format", None)
                    resp = requests.post(
                        GROQ_URL, headers=headers, json=body, timeout=(10, timeout)
                    )
                    elapsed = time.time() - t0

                if resp.status_code == 404:
                    print(
                        f"   [Groq] ❌ HTTP 404 for '{chosen_model}': {resp.text[:200]}",
                        flush=True,
                    )
                    last_err = requests.HTTPError(
                        f"404 Model Not Found: {chosen_model}", response=resp
                    )
                    if not expanded:
                        expanded = True
                        for m in _discover_chat_models(api_key):
                            if m not in models_to_try:
                                models_to_try.append(m)
                    break

                if resp.status_code == 429:
                    wait_hdr = resp.headers.get("retry-after")
                    rem_tok = resp.headers.get("x-ratelimit-remaining-tokens", "?")
                    rst_tok = resp.headers.get("x-ratelimit-reset-tokens", "?")
                    raw_wait = (
                        float(wait_hdr)
                        if wait_hdr and wait_hdr.replace(".", "", 1).isdigit()
                        else 5.0
                    )
                    print(
                        f"   [Groq] 🚦 HTTP 429 after {elapsed:.1f}s | retry-after={wait_hdr}s | "
                        f"rem_tokens={rem_tok} (reset {rst_tok})",
                        flush=True,
                    )
                    last_err = requests.HTTPError(
                        f"429 Rate/Quota Limit (retry-after={wait_hdr}s)", response=resp
                    )
                    if raw_wait > MAX_RETRY_WAIT_SEC:
                        if not expanded:
                            expanded = True
                            for m in _discover_chat_models(api_key):
                                if m not in models_to_try:
                                    models_to_try.append(m)
                        break
                    if attempt < retries:
                        time.sleep(raw_wait)
                        continue
                    break

                if resp.status_code in (500, 502, 503, 504):
                    last_err = requests.HTTPError(
                        f"HTTP {resp.status_code}", response=resp
                    )
                    if attempt < retries:
                        time.sleep(2 * attempt)
                        continue
                    break

                if not resp.ok:
                    print(
                        f"   [Groq] ❌ HTTP {resp.status_code}: {resp.text[:300]}",
                        flush=True,
                    )
                    resp.raise_for_status()

                payload = resp.json()
                usage = payload.get("usage", {})
                print(
                    f"   [Groq] ✅ HTTP 200 in {elapsed:.1f}s "
                    f"(in={usage.get('prompt_tokens', '?')}, out={usage.get('completion_tokens', '?')} tokens)",
                    flush=True,
                )
                last_model_used = chosen_model
                content = payload["choices"][0]["message"].get("content") or ""
                return _THINK.sub("", content).strip()

    raise RuntimeError(f"All Groq keys and models exhausted. Last error: {last_err}")


def ask(prompt: str, system: str = None, **kw) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    return chat(messages, **kw)


def parse_json(text: str):
    s = _THINK.sub("", text or "").replace("```json", "").replace("```", "").strip()
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in LLM reply")
    i = min(starts)
    j = s.rfind("}" if s[i] == "{" else "]")
    if j < i:
        raise ValueError("unterminated JSON in LLM reply")
    return json.loads(s[i : j + 1])


def ask_json(prompt: str, system: str = None, **kw):
    kw.setdefault("json_mode", True)
    return parse_json(ask(prompt, system=system, **kw))
