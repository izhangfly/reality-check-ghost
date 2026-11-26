"""Instruction -> (target phrase, destination phrase, family guess).

Closed vocabulary first (colours x object nouns, with synonyms), then a regex noun-phrase fallback so
unseen nouns ("the lemon") still become SAM 3 text prompts. No LLM: the judged container has no network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

COLORS = ("red", "green", "blue", "yellow", "white", "black", "orange", "pink", "purple")
OBJECTS = ("cup", "plate", "bin", "cube", "can", "cereal box", "bread", "milk carton", "bottle", "coaster", "bowl")
FAMILIES = ("lift", "pick", "place", "stack", "tip", "bin", "unknown")

# synonym -> canonical noun (multi-word keys are matched before single words)
SYNONYMS = {
    "cereal box": "cereal box", "cereal": "cereal box", "milk carton": "milk carton", "milk": "milk carton",
    "carton": "milk carton", "mug": "cup", "glass": "cup", "dish": "plate", "saucer": "plate",
    "basket": "bin", "bucket": "bin", "container": "bin", "tray": "bin", "block": "cube", "brick": "cube",
    "loaf": "bread", "tin": "can", "soda": "can", "drink": "can", "flask": "bottle", "mat": "coaster",
}
for _o in OBJECTS:
    SYNONYMS.setdefault(_o, _o)
_COLOR_SYN = {"grey": "black", "gray": "black", "violet": "purple", "magenta": "pink", "cyan": "blue"}

_DETS = {"the", "a", "an", "that", "this", "your", "my", "its", "some"}
_PREPS = ("onto", "into", "inside", "on", "in", "to", "beside", "toward", "towards", "above", "near")
_STOP = set(_PREPS) | _DETS | {
    "and", "then", "it", "so", "with", "of", "up", "down", "over", "from", "please", "carefully", "gently",
    "is", "be", "that", "which", "top", "left", "right", "front", "back", "side", "slowly", "quickly",
    "pick", "lift", "raise", "put", "place", "move", "stack", "tip", "grab", "grasp", "take", "set",
    "drop", "bring", "carry", "push", "knock", "topple", "hold", "transfer", "load",
}
_PRONOUN_NOUNS = {"one", "other", "it", "same", "another"}


@dataclass
class Phrase:
    color: str = ""
    noun: str = ""
    known: bool = True      # noun from the closed vocabulary

    @property
    def text(self) -> str:
        return " ".join(w for w in (self.color, self.noun) if w)

    def __bool__(self) -> bool:
        return bool(self.noun or self.color)


@dataclass
class Parsed:
    target: Phrase
    destination: Phrase | None
    family: str
    instruction: str = ""

    def as_tuple(self) -> tuple[str, str | None, str]:
        return self.target.text, (self.destination.text if self.destination else None), self.family


def _normalise(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s-]", " ", s)
    s = s.replace("-", " ")
    reps = [
        (r"\bon top of\b", "onto"), (r"\bon to\b", "onto"), (r"\bin to\b", "into"), (r"\binside of\b", "inside"),
        (r"\bnext to\b", "beside"),
        (r"\b(?:tip|knock|push|turn|flip|topple)\w* ((?:\w+ ){0,3})over\b", r"tip \1"),
        (r"\bknock\w* down\b", "tip"), (r"\btopple\w*\b", "tip"),
        (r"\bpick\w* ((?:\w+ ){0,3})up\b", r"pick \1"), (r"\blift\w* up\b", "lift"), (r"\bput down\b", "put"),
    ]
    for a, b in reps:
        s = re.sub(a, b, s)
    return re.sub(r"\s+", " ", s).strip()


def _find_family(s: str, dest: Phrase | None, target: Phrase) -> str:
    w = set(s.split())
    if w & {"tip", "tipped", "tips"} or re.search(r"\b(fall|lay|lie|sideways|upside)\b", s):
        return "tip"
    if w & {"stack", "stacks", "stacked", "stacking"}:
        return "stack"
    if dest is not None:
        if dest.noun == "bin":
            return "bin"
        if target.noun and dest.noun == target.noun and target.noun in ("cup", "cube", "bowl", "plate"):
            return "stack"
        return "place"
    if w & {"lift", "lifts", "raise", "raises", "elevate", "hoist"}:
        return "lift"
    if w & {"pick", "grab", "grasp", "take", "hold", "get", "fetch"}:
        return "pick"
    return "unknown"


def _scan_np(tokens: list[str]) -> Phrase:
    """First noun phrase in tokens: closed vocabulary, else regex fallback."""
    # closed vocabulary (two-word synonyms first)
    for i in range(len(tokens)):
        two = " ".join(tokens[i:i + 2])
        noun, span = None, 0
        if two in SYNONYMS and " " in two:
            noun, span = SYNONYMS[two], 2
        elif tokens[i] in SYNONYMS:
            noun, span = SYNONYMS[tokens[i]], 1
        if noun is None:
            continue
        color = ""
        for j in range(i - 1, max(-1, i - 4), -1):
            c = _COLOR_SYN.get(tokens[j], tokens[j])
            if c in COLORS:
                color = c
                break
            if tokens[j] in _DETS or tokens[j] in _PREPS:
                break
        return Phrase(color, noun, True)
    # regex noun-phrase fallback: [det] (colour|adj)* noun, stopping at stop words
    for i, t in enumerate(tokens):
        if t in _DETS or i == 0:
            j = i + 1 if t in _DETS else i
            words = []
            while j < len(tokens) and tokens[j] not in _STOP:
                words.append(tokens[j])
                j += 1
            if not words:
                continue
            color = ""
            rest = []
            for wd in words:
                c = _COLOR_SYN.get(wd, wd)
                if c in COLORS and not color:
                    color = c
                else:
                    rest.append(wd)
            noun = " ".join(rest[-2:]) if rest else ""
            if noun in _PRONOUN_NOUNS:
                noun = "one"
            if noun or color:
                return Phrase(color, noun, False)
    # bare colour
    for t in tokens:
        c = _COLOR_SYN.get(t, t)
        if c in COLORS:
            return Phrase(c, "", True)
    return Phrase("", "", False)


def parse_instruction(instruction: str) -> Parsed:
    s = _normalise(instruction or "")
    tokens = s.split()
    # split at the first destination preposition that follows a noun phrase
    split = None
    for i, t in enumerate(tokens):
        if t in _PREPS and i > 0:
            left = _scan_np(tokens[:i])
            if left:
                split = i
                break
    if split is None:
        target = _scan_np(tokens)
        dest = None
    else:
        target = _scan_np(tokens[:split])
        dest = _scan_np(tokens[split + 1:])
        if not dest:
            dest = None
    if dest is not None:
        # "the red one" / "the other one" / "it" -> reuse the target noun
        if dest.noun in ("", "one") or dest.noun in _PRONOUN_NOUNS:
            dest = Phrase(dest.color, target.noun, target.known) if (dest.color or dest.noun) else None
    family = _find_family(s, dest, target)
    if family in ("lift", "tip"):
        dest = None
    return Parsed(target, dest, family, instruction)


def parse(instruction: str) -> tuple[str, str | None, str]:
    """(target phrase, destination phrase or None, family guess)."""
    return parse_instruction(instruction).as_tuple()


def grounded_text(target: str, destination: str | None, family: str) -> str:
    """Policy-side text such as 'pick [red cup] -> place on [green plate]'."""
    t = f"[{target or 'object'}]"
    if family == "tip":
        return f"tip over {t}"
    if family == "lift":
        return f"lift {t}"
    if destination:
        prep = "into" if family == "bin" else "on"
        return f"pick {t} -> place {prep} [{destination}]"
    return f"pick {t}"
