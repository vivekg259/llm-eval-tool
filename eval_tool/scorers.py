"""Heuristic scorers. These run offline, with no API key.

Three questions are answered for every response:
1. Accuracy            — how close is the response to the expected answer?
2. Instruction-following — did it obey constraints (length, format, keywords)?
3. Hallucination risk  — does it contain claims that look unsupported?
   (numbers/dates/citations that appear in neither the prompt nor the
   expected answer, absolute claims, fake-looking references, ...)

Heuristics are a *triage* signal, not ground truth. The optional
LLM-as-judge in judge.py gives a second, model-based opinion.
"""

from __future__ import annotations

import json
import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "it", "this", "that", "with", "as", "at", "by",
}

ABSOLUTE_CLAIMS = [
    "always", "never", "guaranteed", "100%", "everyone knows",
    "proven fact", "without a doubt", "definitely true",
]

REFUSAL_PHRASES = [
    "i cannot", "i can't", "i am unable", "as an ai", "i don't know",
    "i do not know", "sorry, i",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def normalize(text: str) -> str:
    return " ".join(tokenize(text))


# ---------------------------------------------------------------- accuracy
def score_accuracy(response: str, expected: str | None) -> dict:
    """Token-overlap F1 against the expected answer (0.0–1.0)."""
    if not expected:
        return {"score": None, "exact_match": None,
                "note": "no expected answer provided"}
    if normalize(response) == normalize(expected):
        return {"score": 1.0, "exact_match": True, "note": "exact match"}

    resp = Counter(content_tokens(response))
    exp = Counter(content_tokens(expected))
    if not exp:
        return {"score": None, "exact_match": False, "note": "empty expected"}
    overlap = sum((resp & exp).values())
    precision = overlap / max(sum(resp.values()), 1)
    recall = overlap / sum(exp.values())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "score": round(f1, 3),
        "exact_match": False,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "note": "token-overlap F1 vs expected answer",
    }


# ------------------------------------------------------- instruction checks
def count_sentences(text: str) -> int:
    """Count sentences by their ending punctuation (. ! ?).

    A decimal point ("3.5") does not end a sentence, because it is not
    followed by a space. Text with no ending punctuation still counts as
    one sentence; empty text counts as zero.
    """
    stripped = (text or "").strip()
    if not stripped:
        return 0
    endings = re.findall(r"[.!?]+(?=\s|$)", stripped)
    return max(len(endings), 1)


def _parse_prompt_constraints(prompt: str) -> dict:
    """Pull simple, checkable constraints out of the prompt text itself."""
    p = prompt.lower()
    found: dict = {}
    m = re.search(r"(?:in|within|max(?:imum)?|under)\s+(?:of\s+)?(\d+)\s+words", p)
    if m:
        found["max_words"] = int(m.group(1))
    if "one word" in p or "single word" in p:
        found["max_words"] = 1
    m = re.search(r"(?:in|within|max(?:imum)?|under)\s+(?:of\s+)?(\d+)\s+sentences?", p)
    if m:
        found["max_sentences"] = int(m.group(1))
    if "one sentence" in p or "single sentence" in p:
        found["max_sentences"] = 1
    if "bullet" in p:
        found["format"] = "bullets"
    if "json" in p:
        found["format"] = "json"
    if "yes or no" in p:
        found["format"] = "yes_no"
    return found


def score_instructions(prompt: str, response: str,
                       constraints: dict | None = None) -> dict:
    """Check explicit constraints first, then constraints parsed from prompt.

    Supported constraint keys in the dataset:
      max_words (int), min_words (int), max_sentences (int),
      min_sentences (int), must_include (list[str]),
      must_not_include (list[str]), format ("json" | "bullets" | "yes_no"),
      json_keys (list[str] — keys a JSON-object response must contain)
    """
    checks: list[dict] = []
    merged = {**_parse_prompt_constraints(prompt), **(constraints or {})}
    words = response.split()

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": passed, "detail": detail})

    add("non_empty", bool(response.strip()), f"{len(words)} words")
    if "max_words" in merged:
        add("max_words", len(words) <= merged["max_words"],
            f"{len(words)} <= {merged['max_words']} words")
    if "min_words" in merged:
        add("min_words", len(words) >= merged["min_words"],
            f"{len(words)} >= {merged['min_words']} words")
    if "max_sentences" in merged or "min_sentences" in merged:
        sentences = count_sentences(response)
        if "max_sentences" in merged:
            add("max_sentences", sentences <= merged["max_sentences"],
                f"{sentences} <= {merged['max_sentences']} sentences")
        if "min_sentences" in merged:
            add("min_sentences", sentences >= merged["min_sentences"],
                f"{sentences} >= {merged['min_sentences']} sentences")
    for phrase in merged.get("must_include", []):
        add(f"must_include:{phrase}", phrase.lower() in response.lower(),
            "required phrase present" if phrase.lower() in response.lower()
            else "required phrase missing")
    for phrase in merged.get("must_not_include", []):
        add(f"must_not_include:{phrase}", phrase.lower() not in response.lower(),
            "forbidden phrase absent" if phrase.lower() not in response.lower()
            else "forbidden phrase present")

    fmt = merged.get("format")
    required_keys = merged.get("json_keys") or []
    if fmt == "json" or required_keys:
        try:
            parsed = json.loads(response)
            valid_json = True
        except (ValueError, TypeError):
            parsed, valid_json = None, False
        if fmt == "json":
            add("format:json", valid_json,
                "valid JSON" if valid_json else "response is not valid JSON")
        if required_keys:
            # A list/scalar/invalid response has none of the required keys.
            missing = [k for k in required_keys
                       if not isinstance(parsed, dict) or k not in parsed]
            add("format:json_keys", not missing,
                "all required keys present" if not missing
                else f"missing keys: {', '.join(missing)}")
    if fmt == "bullets":
        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        bullet_lines = [ln for ln in lines if ln.startswith(("-", "*", "•"))]
        add("format:bullets", bool(lines) and len(bullet_lines) == len(lines),
            f"{len(bullet_lines)}/{len(lines)} lines are bullets")
    elif fmt == "yes_no":
        first = tokenize(response)[:1]
        add("format:yes_no", first in (["yes"], ["no"]),
            f"starts with {first or 'nothing'}")

    passed = sum(1 for c in checks if c["passed"])
    return {
        "score": round(passed / len(checks), 3) if checks else None,
        "passed": passed,
        "total": len(checks),
        "checks": checks,
    }


# ------------------------------------------------------------ hallucination
def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", text or ""))


def flag_hallucinations(prompt: str, response: str,
                        expected: str | None = None) -> dict:
    """Flag claims that look unsupported. Returns risk level + reasons."""
    flags: list[str] = []
    supported_text = f"{prompt} {expected or ''}"

    unsupported_numbers = _numbers(response) - _numbers(supported_text)
    if unsupported_numbers:
        flags.append(
            "numbers not in prompt/expected: "
            + ", ".join(sorted(unsupported_numbers)[:5]))

    years = {y for y in re.findall(r"\b(?:19|20)\d{2}\b", response)}
    unsupported_years = years - set(re.findall(r"\b(?:19|20)\d{2}\b", supported_text))
    if unsupported_years:
        flags.append("dates not in prompt/expected: "
                     + ", ".join(sorted(unsupported_years)[:5]))

    low = response.lower()
    for phrase in ABSOLUTE_CLAIMS:
        if phrase in low:
            flags.append(f"absolute claim: '{phrase}'")
    if re.search(r"\[\d+\]|according to (?:a|the) (?:study|report|research)", low):
        flags.append("citation-style claim that cannot be verified offline")
    if "http" in low and "http" not in supported_text.lower():
        flags.append("URL not present in prompt/expected (may be fabricated)")
    if any(p in low for p in REFUSAL_PHRASES):
        flags.append("refusal / 'I don't know' style response")

    risk = "low" if not flags else "medium" if len(flags) <= 2 else "high"
    return {"risk": risk, "flags": flags}
