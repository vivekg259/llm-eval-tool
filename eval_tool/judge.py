"""Optional LLM-as-judge using Gemini or OpenAI.

Only runs when you pass --judge and the matching API key is present in the
environment (GEMINI_API_KEY or OPENAI_API_KEY). Keys are read from the
environment only — never hard-code a key in this file.

Uses only the Python standard library (urllib), so no pip install is needed.
"""

from __future__ import annotations

import json
import os
import urllib.request

JUDGE_PROMPT = """You are a strict evaluator of LLM responses.
Given a prompt, an expected answer (may be empty) and the model's response,
reply with ONLY a JSON object, no markdown, in exactly this shape:
{"accuracy": 0.0, "instruction_following": 0.0, "hallucination_risk": "low|medium|high", "reason": "one short sentence"}
Scores are between 0.0 and 1.0.

PROMPT: {prompt}
EXPECTED: {expected}
RESPONSE: {response}"""


def _post_json(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def _parse_judge_text(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"judge did not return JSON: {text[:120]!r}")
    return json.loads(text[start:end + 1])


def judge_with_gemini(prompt: str, response: str, expected: str | None) -> dict:
    key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")
    data = _post_json(url, {"contents": [{"parts": [{"text": JUDGE_PROMPT.format(
        prompt=prompt, expected=expected or "", response=response)}]}]}, {})
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_judge_text(text)


def judge_with_openai(prompt: str, response: str, expected: str | None) -> dict:
    key = os.environ["OPENAI_API_KEY"]
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    data = _post_json(
        "https://api.openai.com/v1/chat/completions",
        {"model": model, "temperature": 0, "messages": [{"role": "user",
         "content": JUDGE_PROMPT.format(prompt=prompt,
                                        expected=expected or "",
                                        response=response)}]},
        {"Authorization": f"Bearer {key}"})
    return _parse_judge_text(data["choices"][0]["message"]["content"])


def run_judge(provider: str, prompt: str, response: str,
              expected: str | None) -> dict:
    """provider: 'gemini' | 'openai' | 'auto'. Returns a dict; on any
    problem returns {'error': ...} instead of crashing the whole run."""
    if provider == "auto":
        provider = ("gemini" if os.environ.get("GEMINI_API_KEY")
                    else "openai" if os.environ.get("OPENAI_API_KEY") else "none")
    if provider == "none":
        return {"error": "no GEMINI_API_KEY / OPENAI_API_KEY in environment"}
    env_key = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    if not os.environ.get(env_key):
        return {"error": f"{env_key} not set in environment"}
    try:
        fn = judge_with_gemini if provider == "gemini" else judge_with_openai
        return {"provider": provider, **fn(prompt, response, expected)}
    except Exception as exc:  # network, quota, bad JSON — report, don't crash
        return {"provider": provider, "error": str(exc)}
