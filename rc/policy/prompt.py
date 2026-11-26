"""The one prompt function shared by training data and the judged policy (train text == test text).

    prompt("put the red cup on the blue plate")                      -> "place [red cup] on [blue plate]"
    prompt(..., quality="good")                                      -> "... | quality: good"   (RECAP-lite)

RECAP-lite (pi*0.6, arXiv 2511.14759): every training segment carries a quality tag; expert segments and
the student's own actions that made progress are "good", the student's actions that led nowhere are "bad".
At test time the policy always asks for "good". Only used by language-conditioned backbones.
"""
from __future__ import annotations

QUALITY_SEP = " | quality: "


def prompt(instruction: str, target: str | None = None, destination: str | None = None,
           quality: str | None = None, grounded: bool = True) -> str:
    text = instruction
    if grounded:
        try:
            from ..perception.parse import grounded_text, parse
            tgt, dst, fam = parse(instruction)
            text = grounded_text(target or tgt, destination or dst, fam)
        except Exception:  # noqa: BLE001
            text = instruction
    if quality:
        text = f"{text}{QUALITY_SEP}{quality}"
    return text


def strip_quality(text: str) -> str:
    return text.split(QUALITY_SEP)[0]
