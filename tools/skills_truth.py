"""Evaluation only: fastener_v2 policy with perception snapped to simulator truth (never used in a submission).

`tools/eval_fastener.py --truth` sets `policy.truth_fn`, but the v2 `VLMPolicy` ignores it. This factory adds the
v0 snapping on top of v2, so a run separates skill failures from perception failures:

    python tools/eval_fastener.py --policy-path $PWD/submission/fastener_v2 \
        --factory tools.skills_truth:TruthVLMPolicy --truth --seeds 0-5 --workers 3

RC_TRUTH_MODE=snap (default): every part vision reports is snapped to the nearest true part within 8 cm, and the
fixture to its true pose; parts vision missed stay missed. RC_TRUTH_MODE=full additionally appends true parts that
vision missed (pure skill test).
"""
from __future__ import annotations

import math
import os

import numpy as np
from vlm_local.classical import vision as V
from vlm_local.classical.scene_interface import normalize_scene
from vlm_local.policy import VLMPolicy


class TruthVLMPolicy(VLMPolicy):
    truth_fn = None
    truth_radius = 0.08

    def _estimate(self, obs):
        self.vision_calls += 1
        try:
            raw = V.estimate_scene(obs)
            if self.truth_fn is not None:
                raw = self._snap_to_truth(raw)
            return normalize_scene(raw)
        except Exception:  # noqa: BLE001
            self.vision_errors += 1
            return None

    def _snap_to_truth(self, raw: dict) -> dict:
        parts, fixture = self.truth_fn()
        used: set[int] = set()
        for p in raw.get("parts", []):
            pos = np.asarray(p.get("position", [0, 0, 0]), float)
            best, bd = None, self.truth_radius
            for i, (_kit, _shape, tpos, _axis, _pose) in enumerate(parts):
                d = float(np.linalg.norm(np.asarray(tpos[:2]) - pos[:2]))
                if d < bd and i not in used:
                    best, bd = i, d
            if best is None:
                continue
            used.add(best)
            kit, shape, tpos, axis, pose = parts[best]
            p.update({"kind": kit, "shape": shape, "position": [float(x) for x in tpos], "pose": pose,
                      "axis": [float(x) for x in axis], "yaw": float(math.atan2(axis[1], axis[0])), "confidence": 0.99})
        if os.environ.get("RC_TRUTH_MODE", "snap") == "full":
            for i, (kit, shape, tpos, axis, pose) in enumerate(parts):
                if i in used:
                    continue
                raw.setdefault("parts", []).append({
                    "kind": kit, "shape": shape, "position": [float(x) for x in tpos], "pose": pose,
                    "axis": [float(x) for x in axis], "yaw": float(math.atan2(axis[1], axis[0])),
                    "confidence": 0.99, "occluded": False, "views": ["left", "right"]})
        if fixture is not None:
            raw["fixture_position"] = [float(fixture[0]), float(fixture[1]), 0.0]
            raw["fixture_yaw"] = float(fixture[2])
            raw.pop("seats", None)
        return raw
