"""Scoring and test-case loading for the evaluation sweep.

Reads data/test.jsonl directly (one line per document, with a list of
question/answer "samples")
"""

import json
import re
from pathlib import Path

_NUM_TOKEN_RE = re.compile(r'-?\d[\d,]*\.?\d*')
_IMAGE_EXT_FALLBACKS = [".jpg", ".jpeg", ".png"]


def score_answer(pred: str, case: dict) -> float:
    """Case/whitespace-insensitive exact match, or the ground truth appearing as a
    substring of the prediction.
    """
    expected_norm = str(case["ground_truth"]).strip().lower()
    predicted_norm = str(pred).strip().lower()
    if expected_norm == predicted_norm:
        return 1.0
    if re.fullmatch(r'-?\d+(\.\d+)?', expected_norm):
        expected_value = float(expected_norm)
        for tok in _NUM_TOKEN_RE.findall(predicted_norm):
            try:
                if float(tok.replace(',', '')) == expected_value:
                    return 1.0
            except ValueError:
                continue
        return 0.0
    return 1.0 if expected_norm in predicted_norm else 0.0


def resolve_image_path(doc: dict, data_dir: Path) -> Path | None:
    """doc["image"] is a path relative to data/ (e.g. "images/real/foo.jpg").
    Some sources record a different extension in the jsonl than what's
    actually on disk, so fall back to the other common extensions on the same
    stem before giving up.
    """
    if not doc.get("image"):
        return None
    image_path = Path(doc["image"])
    full_path = image_path if image_path.is_absolute() else data_dir / image_path
    if full_path.exists():
        return full_path
    for ext in _IMAGE_EXT_FALLBACKS:
        candidate = full_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


def load_test_cases(test_jsonl: Path, data_dir: Path) -> list[dict]:
    cases = []
    idx = 0
    with open(test_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            image_path = resolve_image_path(doc, data_dir)
            for sample in doc.get("samples", []):
                cases.append({
                    "id": f"test-{idx}",
                    "image": str(image_path) if image_path is not None else None,
                    "question": str(sample.get("prompt", "")).strip(),
                    "ground_truth": str(sample.get("answer", "")).strip(),
                })
                idx += 1
    return cases
