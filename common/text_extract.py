"""Parsing helpers for model completions of the form
`<think>...</think>\n{answer text or {"answer": ...} JSON}`.
"""

import json


def extract_answer(text: str) -> str:
    """Return the part after </think>, or the whole text if no thinking block.

    If that tail parses as JSON with an "answer" key (e.g. {"answer": "25"}),
    return the stringified value instead -- otherwise a correct prediction like
    that would only match a ground truth of "25" via lucky substring overlap
    rather than a real comparison.
    """
    tail = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    try:
        parsed = json.loads(tail)
        if isinstance(parsed, dict) and "answer" in parsed:
            return str(parsed["answer"]).strip()
    except (json.JSONDecodeError, ValueError):
        pass
    return tail


def extract_thinking(text: str) -> str:
    """Return the model's reasoning content, or "" if there's no </think> at all."""
    if "</think>" not in text:
        return ""
    before = text.split("</think>", 1)[0]
    if "<think>" in before:
        before = before.split("<think>", 1)[1]
    return before.strip()
