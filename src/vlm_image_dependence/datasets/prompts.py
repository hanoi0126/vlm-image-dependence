"""Prompts."""

from __future__ import annotations

import re
from typing import Any

ANSWER_FORMAT = "End with a plain line containing Answer: followed by exactly one option letter. Do not include option text or Markdown on that line."

DIRECT = "Choose one listed option. Give only the final answer without explanation. " + ANSWER_FORMAT

COT = (
    "Inspect the image and reason step by step in at most 120 words using its visible evidence. "
    + ANSWER_FORMAT
)

INSTRUCTIONS = {"direct": DIRECT, "cot": COT, "cot_prompt_direct_answer": COT}


def assistant_prefix(mode: str) -> str:
    return "Answer:" if mode == "cot_prompt_direct_answer" else ""


def score_continuation(text: str, item: dict[str, Any], mode: str) -> dict[str, Any]:
    prefix = assistant_prefix(mode)
    scored_text = prefix + text
    return {"assistant_prefix": prefix, "scored_text": scored_text, **score(scored_text, item)}


def question_text(item: dict[str, Any], mode: str) -> str:
    if item.get("answer_type") == "integer":
        instruction = (
            INSTRUCTIONS[mode]
            .replace("Choose one listed option. ", "")
            .replace("one option letter", "one nonnegative integer")
            .replace("option text", "extra text")
        )
        return f"{item['question']}\n\n{instruction}"
    choices = "\n".join(f"{key}. {value}" for key, value in item["choices"].items())
    return f"{item['question']}\n\nOptions:\n{choices}\n\n{INSTRUCTIONS[mode]}"


def score(text: str, item: dict[str, Any]) -> dict[str, Any]:
    pattern = r"[0-9]+" if item.get("answer_type") == "integer" else r"[A-Z]"
    matches = re.findall(rf"(?m)^Answer: ({pattern})\s*$", text.strip())
    last = text.strip().splitlines()[-1] if text.strip() else ""
    parsed = matches[0] if len(matches) == 1 and re.fullmatch(rf"Answer: {pattern}", last) else None
    valid = parsed in item["choices"] if parsed else False
    return {
        "parsed_answer": parsed,
        "format_valid": valid,
        "strict_correct": valid and parsed == item["answer"],
    }
