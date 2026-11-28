"""GT backend: answers text prompts from simulator masks (Privileged.masks) by name matching.

Used to measure the segmenter's error and as an oracle grounding. Names are matched by colour and
object words ("red_cup" matches "red cup", "cup" and "object"). Goal-image masks are read from
Privileged.masks["goal_overhead"] (or "goal") when the sim provides them; otherwise the colour
backend answers for the goal image.
"""
from __future__ import annotations

import re

import numpy as np

from rc.common.types import Privileged

from .backends import NON_OBJECT_WORDS, ROBOT_WORDS, is_robot_prompt
from .masks import Instance, color_name_pixels, resize_mask
from .parse import COLORS, SYNONYMS, _scan_np


def name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[_\-\s/.:0-9]+", name.lower()) if t]


def name_color_noun(name: str, rgb: tuple | None = None) -> tuple[str, str]:
    toks = name_tokens(name)
    color = next((t for t in toks if t in COLORS), "")
    noun = ""
    for i in range(len(toks)):
        two = " ".join(toks[i:i + 2])
        if " " in two and two in SYNONYMS:
            noun = SYNONYMS[two]
            break
        if toks[i] in SYNONYMS:
            noun = SYNONYMS[toks[i]]
            break
    if not color and rgb is not None:
        c = np.clip(np.asarray(rgb[:3], float) * (255.0 if max(rgb[:3]) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        color = color_name_pixels(c.reshape(1, 3))
    return color, noun


def is_robot_name(name: str) -> bool:
    n = name.lower()
    return any(w in n for w in ROBOT_WORDS)


def is_object_name(name: str) -> bool:
    n = name.lower()
    return not is_robot_name(n) and not any(w in n for w in NON_OBJECT_WORDS)


def prompt_matches(prompt: str, name: str, rgb: tuple | None = None, object_prompt: str = "object") -> bool:
    p = prompt.lower().strip()
    if is_robot_prompt(p):
        return is_robot_name(name)
    if not is_object_name(name):
        return False
    if p == object_prompt:
        return True
    ph = _scan_np(p.split())
    color, noun = name_color_noun(name, rgb)
    if ph.color and color and ph.color != color:
        return False
    if ph.noun:
        if ph.known:
            return noun == ph.noun
        return ph.noun.split()[-1] in name.lower()
    return bool(ph.color) and ph.color == color


class GTBackend:
    name = "gt"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._color = None

    def goal_ok(self, privileged: Privileged | None, goal_view: str = "goal") -> bool:
        """The goal route needs goal-image masks from the sim; never mix in a weaker segmenter."""
        if privileged is None:
            return False
        if goal_view in privileged.masks or (goal_view == "goal" and "goal_overhead" in privileged.masks):
            return True
        return bool(self.cfg.get("gt_goal_color_fallback", False))

    def segment(self, images: dict[str, np.ndarray], prompts: list[str],
                privileged: Privileged | None = None) -> dict[str, dict[str, list[Instance]]]:
        if privileged is None:
            raise ValueError("gt backend needs privileged=Privileged(...) with masks")
        out: dict[str, dict[str, list[Instance]]] = {}
        fallback = {}
        obj_prompt = self.cfg.get("sam3_object_prompt", "object")
        for key, img in images.items():
            masks = privileged.masks.get(key)
            if masks is None and key == "goal":
                masks = privileged.masks.get("goal_overhead")
            if masks is None:
                fallback[key] = img
                continue
            hw = img.shape[:2]
            res: dict[str, list[Instance]] = {}
            for p in prompts:
                insts = []
                for name, m in masks.items():
                    st = privileged.objects.get(name) if privileged.objects else None
                    rgb = st.color if st is not None else None
                    if prompt_matches(p, name, rgb, obj_prompt) and m is not None and np.any(m):
                        insts.append(Instance(resize_mask(np.asarray(m, bool), hw), 1.0, {p}, name))
                if is_robot_prompt(p) and len(insts) > 1:          # one robot instance
                    u = np.zeros(hw, bool)
                    for i in insts:
                        u |= i.mask
                    insts = [Instance(u, 1.0, {p}, "robot")]
                res[p] = insts
            out[key] = res
        if fallback:
            if self._color is None:
                from .color_backend import ColorBackend
                self._color = ColorBackend(self.cfg)
            out.update(self._color.segment(fallback, prompts, privileged))
        return out
