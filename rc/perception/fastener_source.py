"""Cameras -> FastenerState for the teacher line (Ian's perception; vendored into submission/teacher/ghost/perception).

    est = Estimator()                      # loads the hybrid perception (classical cameras + fixture, YOLO-pose parts)
    state = est.update(obs, step)          # obs = the /act request dict; returns the current FastenerState
    est.hint("hover", part_name, step)     # teacher events: the next update re-looks with the wrist camera

When it looks: step 0 (both tripods + wrist), the first update after a HOVER or GRASPED hint (wrist camera only,
refining that part), and every `refresh` steps (tripods, updating free parts; names stay stable by matching).
Every other update returns the cached state, so per-step cost is ~0.

Dependencies (vendored next to this file at judge time): `vlm_local.classical` (from submission/fastener_v3, hybrid
perception with a config-driven cell), the teacher's `fastener_state` dataclasses, and `rc.planner.fastener_planner`.

Conventions, checked against simulator truth by tools/test_fastener_source.py: positions are body origins in the
policy world frame; a bolt's R[:, 0] points tip -> head; a nut's flats face body +-x.
"""
from __future__ import annotations

import base64
import io
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()


def _imports():
    """(fastener_state module, planner module, vision module, detector module), judge-time or dev layout."""
    try:
        from ghost import fastener_state as FS  # type: ignore
    except ImportError:
        try:
            from rc.oracle import fastener_state as FS  # type: ignore
        except ImportError:                      # dev: the teacher branch checked out elsewhere
            d = os.environ.get("RC_FASTENER_STATE_DIR")
            if d and d not in sys.path:
                sys.path.insert(0, d)
            import fastener_state as FS  # type: ignore
    try:
        from ghost import planner as PL  # type: ignore
    except ImportError:
        from rc.planner import fastener_planner as PL
    vl = os.environ.get("RC_VLM_LOCAL")           # folder holding the vlm_local package (dev)
    if vl and vl not in sys.path:
        sys.path.insert(0, vl)
    from vlm_local.classical import detector as D  # type: ignore
    from vlm_local.classical import vision as V  # type: ignore
    return FS, PL, V, D


# Printed fixture v3 rev-3 (contestant pack engine/rc_engine/assets/fixture/fixture_v3.json), metres, fixture-local.
SEAT_SPEC = {
    "tray": dict(kind="tray", xy=(-0.0735, 0.0), floor_z=0.004, top_z=0.022, half=(0.0475, 0.111)),
    "bore_m24": dict(kind="hole_vertical", xy=(0.0072, 0.0860), floor_z=0.040, top_z=0.115, diameter=0.028, chamfer=0.008, intended="M24x70"),
    "bore_m16": dict(kind="hole_vertical", xy=(0.0072, 0.0035), floor_z=0.060, top_z=0.115, diameter=0.020, chamfer=0.008, intended="M16x50"),
    "bore_m30": dict(kind="hole_vertical", xy=(0.0072, -0.0825), floor_z=0.010, top_z=0.115, diameter=0.035, chamfer=0.008, intended="M30x100"),
    "hex_m30": dict(kind="hex_pocket", xy=(0.07735, 0.0775), floor_z=0.102, top_z=0.115, across_flats=0.051, chamfer=0.004, intended="M30 nut"),
    "hex_m36": dict(kind="hex_pocket", xy=(0.07735, -0.0050), floor_z=0.100, top_z=0.115, across_flats=0.060, chamfer=0.004, intended="M36 nut"),
    "hex_m24": dict(kind="hex_pocket", xy=(0.07735, -0.0825), floor_z=0.105, top_z=0.115, across_flats=0.041, chamfer=0.004, intended="M24 nut"),
}
BLOCK_TOP_Z, BLOCK_X, HALF_FOOTPRINT = 0.115, (-0.026, 0.125), (0.125, 0.115)


def _decode(img) -> np.ndarray | None:
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        return img
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(img))).convert("RGB"))


class Estimator:
    def __init__(self, refresh: int = 60, match_radius: float = 0.07):
        self.FS, self.PL, self.V, self.D = _imports()
        self.refresh = refresh
        self.match_radius = match_radius
        self.state = None
        self.fixture_info: dict | None = None
        self.last_full = -10**9
        self.pending: list[tuple[str, str, int]] = []
        self.held: str | None = None
        self.log: list[dict] = []

    # ----------------------------------------------------------------- public
    def hint(self, event: str, part: str, step: int) -> None:
        self.pending.append((event, part, step))
        if event == "grasped":
            self.held = part
        elif event == "released":
            self.held = None

    def update(self, obs: dict[str, Any], step: int):
        new_episode = self.state is None or step == 0 or step < getattr(self.state, "step", 0)
        if new_episode:
            self._full(obs, step, first=True)
        elif self.pending:
            ev, part, _ = self.pending.pop(0)
            if ev in ("hover", "grasped", "place_pre") and part in self.state.parts:
                self._wrist_relook(obs, step, part)
            self.pending.clear()
        elif step - self.last_full >= self.refresh and self.held is None:
            self._full(obs, step, first=False)
        if self.state is not None and self.state.step != step:
            self.state = replace(self.state, step=step)
        return self.state

    # ----------------------------------------------------------------- building blocks
    def _fixture(self, fx: float, fy: float, fyaw: float):
        FS = self.FS
        c, s = math.cos(fyaw), math.sin(fyaw)
        seats = {}
        for sid, d in SEAT_SPEC.items():
            lx, ly = d["xy"]
            xy = np.array([fx + c * lx - s * ly, fy + s * lx + c * ly])
            seats[sid] = FS.SeatState(sid, d["kind"], xy, d["top_z"], d["floor_z"], fyaw, d.get("diameter", 0.0),
                                      d.get("chamfer", 0.0), d.get("across_flats", 0.0),
                                      fyaw + math.pi / 2 if d["kind"] == "hex_pocket" else 0.0, tuple(d.get("half", (0.0, 0.0))),
                                      d.get("intended", ""))
        fix = FS.FixtureState(fx, fy, fyaw, BLOCK_TOP_Z, BLOCK_X, HALF_FOOTPRINT)
        return fix, seats

    def _part(self, raw: dict, name: str, step: int):
        FS = self.FS
        kit = str(raw.get("kind") or "")
        if kit not in FS.KIT:
            return None
        shape = FS.KIT[kit].shape
        pos = np.asarray(raw.get("position", [0, 0, 0]), float)
        if shape == "bolt":
            # vision reports a direction along the bolt; make it point tip -> head (body +x)
            h2t = raw.get("axis_head_to_tip")
            axis = -np.asarray(h2t, float) if h2t is not None else np.asarray(raw.get("axis", [1, 0, 0]), float)
        else:
            axis = np.asarray(raw.get("axis", [0, 0, 1]), float)
            pose = str(raw.get("pose", "lying"))
            if pose in ("lying", "flat") and abs(axis[2]) < 0.7:
                axis = np.array([0.0, 0.0, 1.0])
        if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-6:
            axis = np.array([1.0, 0, 0]) if shape == "bolt" else np.array([0, 0, 1.0])
        yaw = float(raw.get("yaw", 0.0))
        R = FS.rotation_from_axis(shape, axis, yaw)
        pose = str(raw.get("pose", ""))
        cls = {"lying": FS.LYING if shape == "bolt" else FS.FLAT, "standing": FS.STANDING, "leaning": FS.TILTED,
               "on_edge": FS.ON_EDGE}.get(pose, "")
        return FS.PartState(name, kit, pos, R, cls, float(raw.get("confidence", 0.5)), step,
                            str(raw.get("material") or ""))

    def _match(self, parts: list, old: dict) -> dict:
        """Give new estimates the names of the nearest old part of the same kit (stable names across looks)."""
        out, used = {}, set()
        n_new = max([int(k[1:]) for k in old if k[1:].isdigit()] + [-1]) + 1
        for p in parts:
            best, bd = None, self.match_radius
            for name, q in old.items():
                if name in used or q.kit_id != p.kit_id:
                    continue
                d = float(np.linalg.norm(q.pos[:2] - p.pos[:2]))
                if d < bd:
                    best, bd = name, d
            if best is None:
                best = f"p{n_new}"
                n_new += 1
            used.add(best)
            out[best] = replace(p, name=best)
        return out

    def _full(self, obs: dict, step: int, first: bool) -> None:
        raw = self.V.estimate_scene(obs)
        self.last_full = step
        fx, fy, _ = raw.get("fixture_position", [0.66, 0.15, 0.0])
        fyaw = float(raw.get("fixture_yaw", 0.0))
        if first or self.fixture_info is None:
            self.fixture_info = {k: raw[k] for k in ("seats", "seat_meta", "fixture_position", "fixture_yaw",
                                                     "fixture_confidence") if k in raw}
            fix, seats = self._fixture(float(fx), float(fy), fyaw)
        else:
            fix, seats = self.state.fixture, self.state.seats
        parts = [p for p in (self._part(r, f"n{i}", step) for i, r in enumerate(raw.get("parts", []))) if p is not None]
        if first:
            named = {f"p{i}": replace(p, name=f"p{i}") for i, p in enumerate(parts)}
            goals, ordered = self._plan(obs, named, seats)
            self.state = self.FS.FastenerState(step, str(obs.get("task_id") or ""), named, seats, fix, goals, ordered)
        else:
            named = self._match(parts, self.state.parts)
            keep = dict(self.state.parts)
            for k, v in named.items():
                if k != self.held:
                    keep[k] = v
            self.state = replace(self.state, parts=keep, step=step)
        self.log.append({"step": step, "kind": "full", "n": len(parts)})

    def _plan(self, obs: dict, parts: dict, seats: dict):
        FS = self.FS
        names = list(parts)
        plist = [{"kit": parts[n].kit_id, "shape": parts[n].shape, "pos": tuple(parts[n].pos),
                  "material": parts[n].material or None, "confidence": parts[n].confidence} for n in names]
        sxyz = {k: (s.xy[0], s.xy[1], s.top_z) for k, s in seats.items()}
        p = self.PL.plan(str(obs.get("instruction") or ""), plist, sxyz)
        goals = []
        for g in p.goals:
            if g.dest.startswith("on:"):
                goals.append(FS.GoalState(names[g.part], "", names[int(g.dest.split(":")[1])]))
            elif g.dest.startswith("over:"):
                goals.append(FS.GoalState(names[g.part], g.dest.split(":", 1)[1]))
            else:
                goals.append(FS.GoalState(names[g.part], g.dest))
        self.log.append({"step": 0, "kind": "plan", "goals": [(g.part, g.seat, g.on) for g in goals], "notes": p.notes})
        return goals, bool(p.ordered)

    def _wrist_relook(self, obs: dict, step: int, name: str) -> None:
        """Re-measure one part from the wrist camera alone. The detector's 2D keypoints are cast as rays from the
        wrist camera (pose from the joint readings) onto the plane each keypoint must lie in for the part's current
        pose class: the axis height of a lying bolt, the tip of a standing (head-down) bolt, the mid-plane of a flat
        nut or washer. Leaning bolts keep the multi-view estimate."""
        FS, D = self.FS, self.D
        images = obs.get("images") or {}
        img = _decode(images.get("wrist"))
        if img is None:
            return
        det = D.get_detector()
        if det is None:
            return
        h, w = img.shape[:2]
        try:
            dets = det.predict_views({"wrist": img}).get("wrist", [])
            cam = D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
        except Exception as exc:  # noqa: BLE001
            self.log.append({"step": step, "kind": "relook_error", "part": name, "error": repr(exc)})
            return
        cur = self.state.parts[name]
        kit, cls = cur.kit, cur.cls()
        if cur.shape == "bolt" and cls == FS.TILTED:
            self.log.append({"step": step, "kind": "relook_skipped_tilted", "part": name})
            return
        # plane height of keypoints 0, 1, 2 for this pose class (world z, table top = 0)
        if cur.shape == "bolt" and cls == FS.LYING:
            zs = [kit.lying_radius] * 3
        elif cur.shape == "bolt":                                  # standing on its head: tip (kpt 2) on top
            full = kit.length + kit.head_height
            zs = [kit.head_height + 0.5 * kit.length, 0.0, full]
        elif cur.shape == "nut" and cls == FS.ON_EDGE:
            zs = [0.5 * kit.across_flats] * 3
        else:
            zs = [0.5 * kit.thickness] * 3
        zs = [z + self.state.table_z for z in zs]

        def hit(d, k):
            if not d.usable_kpt(k, w, h, 0.3):
                return None
            o, v = cam.unproject_ray(float(d.kpts_xy[k, 0]), float(d.kpts_xy[k, 1]))
            o, v = np.asarray(o, float), np.asarray(v, float)
            if abs(v[2]) < 1e-6:
                return None
            s = (zs[k] - o[2]) / v[2]
            return o + s * v if s > 0 else None

        best, bd = None, 0.08
        for d in dets:
            if d.kind != cur.shape:
                continue
            pts = {k: hit(d, k) for k in (0, 1, 2)}
            anchor = pts[2] if (cur.shape == "bolt" and cls == FS.STANDING and pts[2] is not None) else pts[0]
            if anchor is None:
                anchor = next((p for p in pts.values() if p is not None), None)
            if anchor is None:
                continue
            dist = float(np.linalg.norm(anchor[:2] - cur.pos[:2]))
            same = d.class_name == cur.kit_id
            if dist - (0.01 if same else 0.0) < bd:
                best, bd = (d, pts, anchor), dist
        if best is None:
            self.log.append({"step": step, "kind": "relook_nomatch", "part": name, "n_dets": len(dets)})
            return
        d, pts, anchor = best
        pos, R = cur.pos.copy(), cur.R.copy()
        if cur.shape == "bolt" and cls == FS.LYING:
            H, T = pts[1], pts[2]
            if H is not None and T is not None and np.linalg.norm(H[:2] - T[:2]) > 0.3 * (kit.length + kit.head_height):
                a = np.array([H[0] - T[0], H[1] - T[1], 0.0])
                a /= np.linalg.norm(a)
                R = FS.rotation_from_axis("bolt", a)
                origin = T + (-kit.tip_x) * a                          # tip sits at body x = tip_x
                pos = np.array([origin[0], origin[1], cur.pos[2]])
            elif pts[0] is not None:
                k0 = -0.75 * kit.head_height                            # shank_axis_centre in body x
                pos = np.array([pts[0][0] - k0 * R[0, 0], pts[0][1] - k0 * R[1, 0], cur.pos[2]])
        elif cur.shape == "bolt":                                       # standing: the axis passes through the top
            pos = np.array([anchor[0], anchor[1], cur.pos[2]])
        else:
            if pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], cur.pos[2]])
            if cur.shape == "nut" and cls != FS.ON_EDGE and pts[0] is not None:
                k = next((pts[i] for i in (1, 2) if pts[i] is not None), None)
                if k is not None:
                    v = k - pts[0]
                    yaw = math.atan2(v[1], v[0]) - (math.pi / 2 if k is pts[2] else 0.0)
                    R = FS.rotation_from_axis("nut", np.array([0.0, 0.0, 1.0]), yaw)
        parts = dict(self.state.parts)
        parts[name] = replace(cur, pos=pos, R=R, stamp=step, confidence=max(cur.confidence, float(d.conf)))
        self.state = replace(self.state, parts=parts)
        self.log.append({"step": step, "kind": "relook", "part": name, "moved_m": round(float(np.linalg.norm(pos[:2] - cur.pos[:2])), 4)})


# ------------------------------------------------------------------- simulator adapter (dev and evaluation only)
class CellPerceptionSource:
    """StateSource for the teacher's sim runner: builds the /act-style request from a TabletopCell each update."""

    def __init__(self, cell, refresh: int = 60, jpeg_quality: int = 90):
        from rc.common.types import obs_to_envelope
        self.cell = cell
        self.est = Estimator(refresh=refresh)
        self._env = obs_to_envelope
        self.q = jpeg_quality
        self._step = -1
        self._state = None

    def observe(self, step: int):
        if step == self._step and self._state is not None:
            return self._state
        need = self._state is None or step == 0 or bool(self.est.pending) or step - self.est.last_full >= self.est.refresh
        if need:
            obs = self._env(self.cell.observe(), "cell", cameras=("wrist", "left", "right"), goal_camera="goal",
                            jpeg_quality=self.q)
            obs["step"] = step
            self._state = self.est.update(obs, step)
        else:
            self._state = replace(self._state, step=step)
        self._step = step
        return self._state

    def hint(self, event: str, part: str, step: int) -> None:
        self.est.hint(event, part, step)


# ------------------------------------------------------------------- judge-time module API (ghost.perception)
_EST: Estimator | None = None


def load(weights_dir: str | None = None) -> None:
    """Load the hybrid perception once (detector weights from weights_dir/perception) and warm it."""
    global _EST
    if weights_dir:
        os.environ.setdefault("RC_WEIGHTS_DIR", str(weights_dir))
    _EST = Estimator()
    try:
        _EST.D.warmup_detector()
    except Exception:  # noqa: BLE001  the classical pipeline still runs without the detector
        pass


def estimate(obs: dict[str, Any], prev_state: Any = None):
    """FastenerState for this request. Cheap except at step 0, after a hint, and every `refresh` steps."""
    global _EST
    if _EST is None:
        load()
    step = int(obs.get("step", 0) or 0)
    return _EST.update(obs, step)


def hint(event: str, part: str, step: int) -> None:
    """Teacher events (ghost.fastener_state.Hint): 'hover', 'grasped', 'released', 'place_pre'."""
    if _EST is not None:
        _EST.hint(event, part, step)
