"""Template-lookup pose-state classifier (classical, training-free), behind RC_TEMPLATE_STATE (default 0).

Each part has only a few engine rest states on the table (tasks/tabletop.py START_POSES):
  bolt   lying (on its side, any yaw, head either way) | standing (on its head) | leaning (on its head against the
         block's lean face, tilted tip_over_angle + U(3, 8) deg, tabletop.lean_pose)
  nut    flat | on_edge (a side flat down, axis horizontal along any yaw)
The "template bank" is the kit's exact convex primitives (vision._PART_PRIMS_CACHE, built at import from the kit
dimensions, < 1 ms) x these rest states x yaw. A template is rendered per hypothesis through the view's own camera
model (vision._rasterize_part_in_crop), so the view geometry is exact for every camera / wrist pose instead of being
binned. Matching: IoU of the template silhouette with the detection crop's foreground (pixels that differ in colour
from the crop border's median by > 20 and are brighter than it: grey PLA on the darker table, the #74 / PR #105
foreground), averaged over the cluster's views. The best state wins when it beats the runner-up by a margin; the
best match also gives the yaw (bolt: head direction; nut on edge: the axis).

Modes (RC_TEMPLATE_STATE): "0" off (default) | "shadow" compute and record only (eval telemetry, the policy is
unchanged) | "1" act: the classical pose class / axis is replaced where the template decision is confident.
Hooks: detector.reconstruct_parts (step 0 and every tripod refresh, multi-view) and the wrist re-look of a bolt in
ghost.perception (single view; nuts keep the #105 fit there).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

# Leaning bolts (engine tabletop.lean_pose): tip_over_angle (deg, engine geometry) + U(3, 8) deg from vertical
TIP_OVER_DEG = {"bolt_m16x50": 26.66, "bolt_m24x70": 28.21, "bolt_m30x100": 25.99}
LEAN_OVER_DEG = (3.0, 5.5, 8.0)
LEAN_GAP = 0.0005
BLOCK_X, BLOCK_Y = (-0.026, 0.125), (-0.115, 0.115)
LEAN_REACH_M = float(os.environ.get("RC_TEMPLATE_LEAN_REACH", "0.14"))   # leaning only considered this close to the face

# decision margins (mean IoU). Nut margins chosen on the tune half (even seeds) of the offline run (600 scenes):
# on edge when the on-edge template beats the flat one by 0.06, flat when the flat one wins by 0.04
BOLT_MARGIN = float(os.environ.get("RC_TEMPLATE_BOLT_MARGIN", "0.06"))
NUT_EDGE_MARGIN = float(os.environ.get("RC_TEMPLATE_NUT_EDGE_MARGIN", "0.06"))
NUT_FLAT_MARGIN = float(os.environ.get("RC_TEMPLATE_NUT_FLAT_MARGIN", "0.04"))
MIN_IOU = float(os.environ.get("RC_TEMPLATE_MIN_IOU", "0.35"))
# shapes the hook runs on. Default nuts only: at the decision level the bolt templates did not beat the current
# rules offline (the teacher's near-face rule already reads 96-97 % of leaning bolts as tilted)
KINDS = tuple(k.strip() for k in os.environ.get("RC_TEMPLATE_KINDS", "nut").split(",") if k.strip())
BUDGET_MS = float(os.environ.get("RC_TEMPLATE_BUDGET_MS", "250"))   # per reconstruct_parts call; then classical
CACHE_M = 0.006          # a refresh reuses the decision for the same kit within this of the cached position ...
CACHE_USES = 3           # ... at most this many times
_CALL = {"t0": 0.0}
_CACHE: list[dict] = []
TARGET_SIDE = 64          # crops are rendered at a scale where the detection box is at most ~this many pixels

STATS: dict[str, float] = {}      # eval telemetry only (calls, ms); never read by the policy
LAST: list[dict] = []             # eval telemetry: decisions of the latest reconstruct_parts call
RELOOKS: list[dict] = []          # eval telemetry: wrist re-look decisions (cleared by the harness)


def mode() -> str:
    return os.environ.get("RC_TEMPLATE_STATE", "0").strip()


def enabled() -> bool:
    return mode() in ("1", "shadow")


def acting() -> bool:
    return mode() == "1"


def _count(k: str, v: float = 1.0) -> None:
    STATS[k] = STATS.get(k, 0.0) + v


# ------------------------------------------------------------------------------------------- geometry

def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lean_face_world(fixture_xyyaw, nominal_yaw: float):
    """(face point at u = 0 (world xy), along-face unit (world xy), inward normal (world xy), span (u0, u1))."""
    fx, fy, fyaw = (float(v) for v in fixture_xyyaw)
    k = round((-math.pi / 2 - nominal_yaw) / (math.pi / 2)) % 4
    out = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k])
    depth = (BLOCK_X[1], BLOCK_Y[1], -BLOCK_X[0], -BLOCK_Y[0])[k]
    span = BLOCK_Y if k % 2 == 0 else BLOCK_X
    c, s = math.cos(fyaw), math.sin(fyaw)
    Rf = np.array([[c, -s], [s, c]])
    p0 = np.array([fx, fy]) + Rf @ (depth * out)
    along = Rf @ np.abs(out[::-1])
    inward = -(Rf @ out)
    return p0, along, inward, span


def lean_pose(part, face, u: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Engine tabletop.lean_pose: body origin and R of a bolt on its head leaning `theta` from vertical."""
    p0, along, inward, _span = face
    n = np.array([inward[0], inward[1], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    c, s = math.cos(theta), math.sin(theta)
    x = -c * up - s * n
    z = (n + s * x) / c
    full = part.length + part.head_height
    fp = p0 + u * along
    face_pt = np.array([fp[0], fp[1], 0.0])
    outd = s * full - c * 0.5 * (part.across_flats - part.diameter) + LEAN_GAP
    edge = face_pt - outd * n + LEAN_GAP * up
    return edge - 0.5 * full * x - 0.5 * part.across_flats * z, np.column_stack([x, np.cross(z, x), z])


def bolt_pose(part, ptype: str, x: float, y: float, yaw: float):
    if ptype == "standing":
        R_hd = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        return np.array([x, y, 0.5 * part.full_length]), _rot_z(yaw) @ R_hd
    t = part.lying_tilt
    ct, st = math.cos(-t), math.sin(-t)
    R_t = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return np.array([x, y, part.lying_z]), _rot_z(yaw) @ R_t


def nut_pose(part, ptype: str, x: float, y: float, yaw: float):
    if ptype == "on_edge":
        az = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        ay = np.array([0.0, 0.0, -1.0])
        return np.array([x, y, 0.5 * part.across_flats]), np.column_stack([np.cross(ay, az), ay, az])
    return np.array([x, y, 0.5 * part.thickness]), _rot_z(yaw)


# ------------------------------------------------------------------------------------------- observations

class _View:
    """One detection's foreground in one camera, at a reduced scale (camera intrinsics scaled with it)."""

    def __init__(self, V, img: np.ndarray, xyxy, cam, name: str):
        H, W = img.shape[:2]
        side = max(float(xyxy[2] - xyxy[0]), float(xyxy[3] - xyxy[1]))
        s = 1
        while side / s > TARGET_SIDE * 1.5 and s < 8 and W % (2 * s) == 0 and H % (2 * s) == 0:
            s *= 2
        self.s = s
        self.name = name
        x0, y0 = max(0, int(xyxy[0]) - 6), max(0, int(xyxy[1]) - 6)
        x1, y1 = min(W, int(math.ceil(xyxy[2])) + 6), min(H, int(math.ceil(xyxy[3])) + 6)
        self.ok = x1 - x0 >= 10 and y1 - y0 >= 10
        self.cut = xyxy[0] < 3 or xyxy[1] < 3 or xyxy[2] > W - 3 or xyxy[3] > H - 3
        if not self.ok:
            return
        patch = np.ascontiguousarray(img[y0:y1, x0:x1, :3]).astype(np.float32)
        ring = np.ones(patch.shape[:2], dtype=bool)
        ring[4:-4, 4:-4] = False
        bg = np.median(patch[ring], axis=0)
        m = (np.linalg.norm(patch - bg[None, None, :], axis=-1) > 20.0) & (patch.mean(axis=-1) > float(bg.mean()))
        Hs, Ws = H // s, W // s
        fg = np.zeros((Hs, Ws), dtype=bool)
        if s == 1:
            fg[y0:y1, x0:x1] = m
        else:
            full = np.zeros((H, W), dtype=np.float32)
            full[y0:y1, x0:x1] = m
            fg = full[: Hs * s, : Ws * s].reshape(Hs, s, Ws, s).mean(axis=(1, 3)) >= 0.5
        self.fg = fg
        self.box = (x0 // s, y0 // s, int(math.ceil(x1 / s)), int(math.ceil(y1 / s)))
        self.cam_full = cam
        self.cam = cam if s == 1 else V.Camera(cam.name, cam.pos, cam.mat, cam.fovy_deg, Ws, Hs)
        ys, xs = np.nonzero(m)
        self.n_fg = int(len(xs))
        self.c_uv = (x0 + float(xs.mean()), y0 + float(ys.mean())) if len(xs) else (0.5 * (xyxy[0] + xyxy[2]),
                                                                                     0.5 * (xyxy[1] + xyxy[3]))
        self.weight = 1.0

    def iou(self, V, part, pos, R) -> float:
        rast = V._rasterize_part_in_crop(part, pos, R, self.cam, self.box, pad=1)
        if rast is None:
            return 0.0
        (rx0, ry0, rx1, ry1), pred, _hole = rast
        obs = self.fg[ry0:ry1, rx0:rx1]
        u = float((pred | obs).sum())
        return float((pred & obs).sum()) / u if u > 0 else 0.0

    def centre_xy(self, z: float):
        p = self.cam_full.intersect_z(self.c_uv[0], self.c_uv[1], z)
        return None if p is None else np.asarray(p[:2], float)


def _score(V, views: list[_View], part, pos, R) -> float:
    wsum = sum(v.weight for v in views)
    return sum(v.weight * v.iou(V, part, pos, R) for v in views) / max(wsum, 1e-9)


def _anchor(views: list[_View], z: float, fallback_xy) -> np.ndarray:
    pts = [(v.centre_xy(z), v.weight) for v in views]
    pts = [(p, w) for p, w in pts if p is not None and np.all(np.isfinite(p))]
    if not pts:
        return np.asarray(fallback_xy, float)
    return np.sum([w * p for p, w in pts], axis=0) / sum(w for _, w in pts)


def _ascent(fun, x0: list[float], steps: list[float], rounds: int = 2, iters: int = 4):
    x, best = list(x0), fun(x0)
    st = list(steps)
    for _ in range(rounds):
        for _ in range(iters):
            moved = False
            for i, d in enumerate(st):
                if d == 0:
                    continue
                for sg in (1.0, -1.0):
                    y = list(x)
                    y[i] += sg * d
                    sc = fun(y)
                    if sc > best + 1e-6:
                        x, best, moved = y, sc, True
                        break
            if not moved:
                break
        st = [0.5 * d for d in st]
    return x, best


# ------------------------------------------------------------------------------------------- classifiers

def classify_bolt(V, part, views: list[_View], xy_hint, fixture_xyyaw=None, nominal_yaw: float = 0.0,
                  allow_lean: bool = True) -> dict:
    """Best lying / standing / leaning template for one bolt. Returns per-class best IoU and its pose."""
    out: dict[str, Any] = {}
    xy_hint = np.asarray(xy_hint, float)[:2]
    # lying: yaw = head direction (body +x); anchor at the axis height
    zl = float(part.lying_z)
    best = (-1.0, None)
    for a in (_anchor(views, zl, xy_hint), xy_hint):
        for yd in range(0, 360, 20):
            p, R = bolt_pose(part, "lying", float(a[0]), float(a[1]), math.radians(yd))
            sc = _score(V, views, part, p, R)
            if sc > best[0]:
                best = (sc, [float(a[0]), float(a[1]), math.radians(yd)])
    x, sc = _ascent(lambda q: _score(V, views, part, *bolt_pose(part, "lying", q[0], q[1], q[2])), best[1],
                    [0.004, 0.004, math.radians(8.0)])
    p, R = bolt_pose(part, "lying", *x)
    out["lying"] = {"iou": sc, "pos": p, "R": R}
    # standing: on its head; the silhouette centre is about mid-body
    zs = 0.5 * float(part.full_length)
    best = (-1.0, None)
    for a in (_anchor(views, zs, xy_hint), _anchor(views, 0.35 * zs, xy_hint), xy_hint):
        p, R = bolt_pose(part, "standing", float(a[0]), float(a[1]), 0.0)
        sc = _score(V, views, part, p, R)
        if sc > best[0]:
            best = (sc, [float(a[0]), float(a[1]), 0.0])
    x, sc = _ascent(lambda q: _score(V, views, part, *bolt_pose(part, "standing", q[0], q[1], q[2])), best[1],
                    [0.005, 0.005, math.radians(15.0)])
    p, R = bolt_pose(part, "standing", *x)
    out["standing"] = {"iou": sc, "pos": p, "R": R}
    # leaning: only on the engine's lean face of the (estimated) fixture
    if allow_lean and fixture_xyyaw is not None and part.part_id in TIP_OVER_DEG:
        face = lean_face_world(fixture_xyyaw, nominal_yaw)
        p0, along, inward, span = face
        anchors = [_anchor(views, z, xy_hint) for z in (0.3 * zs, 0.6 * zs)] + [xy_hint]
        dist = min(float(-(a - p0) @ inward) for a in anchors)      # outward distance from the face
        if -0.02 < dist < LEAN_REACH_M:
            margin = part.across_flats / math.sqrt(3.0) + 0.005
            lo, hi = span[0] + margin, span[1] - margin
            th0 = math.radians(TIP_OVER_DEG[part.part_id])
            best = (-1.0, None)
            for a in anchors:
                u0 = float(np.clip((a - p0) @ along, lo, hi))
                for du in (-0.02, 0.0, 0.02):
                    for ov in LEAN_OVER_DEG:
                        q = [float(np.clip(u0 + du, lo, hi)), th0 + math.radians(ov)]
                        sc = _score(V, views, part, *lean_pose(part, face, q[0], q[1]))
                        if sc > best[0]:
                            best = (sc, q)

            def f(q):
                return _score(V, views, part, *lean_pose(part, face, float(np.clip(q[0], lo, hi)),
                                                         float(np.clip(q[1], th0, th0 + math.radians(12)))))
            x, sc = _ascent(f, best[1], [0.006, math.radians(1.5)])
            p, R = lean_pose(part, face, float(np.clip(x[0], lo, hi)), float(np.clip(x[1], th0, th0 + math.radians(12))))
            out["leaning"] = {"iou": sc, "pos": p, "R": R, "u": float(x[0])}
    return out


def classify_nut(V, part, views: list[_View], xy_hint) -> dict:
    out: dict[str, Any] = {}
    xy_hint = np.asarray(xy_hint, float)[:2]
    for ptype, z, yaws, st in (("lying", 0.5 * part.thickness, range(0, 60, 10), 4.0),
                               ("on_edge", 0.5 * part.across_flats, range(0, 180, 15), 6.0)):
        best = (-1.0, None)
        for a in (_anchor(views, z, xy_hint), xy_hint):
            for yd in yaws:
                p, R = nut_pose(part, ptype, float(a[0]), float(a[1]), math.radians(yd))
                sc = _score(V, views, part, p, R)
                if sc > best[0]:
                    best = (sc, [float(a[0]), float(a[1]), math.radians(yd)])
        x, sc = _ascent(lambda q, t=ptype: _score(V, views, part, *nut_pose(part, t, q[0], q[1], q[2])), best[1],
                        [0.003, 0.003, math.radians(st)])
        p, R = nut_pose(part, ptype, *x)
        out[ptype] = {"iou": sc, "pos": p, "R": R, "yaw": float(x[2])}
    return out


def _decide_nut(res: dict) -> tuple[str | None, float]:
    e, f = res["on_edge"]["iou"], res["lying"]["iou"]
    if e >= MIN_IOU and e - f >= NUT_EDGE_MARGIN:
        return "on_edge", e - f
    if f >= MIN_IOU and f - e >= NUT_FLAT_MARGIN:
        return "lying", f - e
    return None, abs(e - f)


def begin_call() -> None:
    """Start of one reconstruct_parts call: telemetry reset and the per-call compute budget."""
    LAST.clear()
    _CALL["t0"] = time.perf_counter()


def _decide(res: dict, margin: float) -> tuple[str | None, float]:
    ranked = sorted(((v["iou"], k) for k, v in res.items()), reverse=True)
    if not ranked:
        return None, 0.0
    m = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0.0)
    if ranked[0][0] < MIN_IOU or m < margin:
        return None, m
    return ranked[0][1], m


# ------------------------------------------------------------------------------------------- hooks

def _V():
    from . import vision as V
    return V


def _nominal_yaw() -> float:
    try:
        from . import cell as _cell
        return float(getattr(_cell, "FIXTURE_NOMINAL_YAW", 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


def precedence() -> str:
    """With RC_STATEHEAD on too: 'sh' (default) the state head's confident nut call stands and the template acts only
    where the head abstained; 'tm' the template's confident call overrides the head."""
    return os.environ.get("RC_TEMPLATE_PREC", "sh").strip()


def step0_decide(cls_name: str, kind: str, pos, axis_t2h, pose_hint: str, cmap: dict, cams: dict,
                 imgs_rgb: dict, fixture_info: dict, defer: bool = False):
    """reconstruct_parts hook. Returns None (keep classical) or (pos, axis_t2h, axis_h2t, yaw, pose_hint) when acting
    and confident. Always records the decision in LAST (shadow telemetry). defer=True: record only (another estimator
    already decided this part's state)."""
    V = _V()
    part = getattr(V, "KIT_PARTS", {}).get(cls_name)
    if part is None or kind not in KINDS:
        return None
    if float(pos[2]) > (0.05 if kind == "nut" else 0.09):
        return None                            # raised (in a pocket / bore, on a part, held): table templates only
    if defer and acting():
        _count("deferred")
        return None                            # the state head decided this nut: nothing to do (shadow still records)
    t0 = time.perf_counter()
    if 1000.0 * (t0 - _CALL["t0"]) > BUDGET_MS and _CALL["t0"] > 0:
        _count("over_budget")
        return None
    xy = np.asarray(pos, float)[:2]
    for c in _CACHE:
        if c["kit"] == cls_name and c["hint"] == pose_hint and c["uses"] < CACHE_USES \
                and float(np.linalg.norm(c["xy"] - xy)) < CACHE_M:
            c["uses"] += 1
            _count("cache_hits")
            LAST.append(dict(c["rec"], cached=True, pos=[float(v) for v in pos], deferred=defer))
            if defer:
                _count("deferred")
                return None
            return _act(c["res"], c["cls"], kind, part, pos, pose_hint)
    views = []
    for vname, det in cmap.items():
        im, cam = imgs_rgb.get(vname), cams.get(vname)
        if not isinstance(im, np.ndarray) or cam is None:
            continue
        v = _View(V, im, det.xyxy, cam, vname)
        if v.ok and not v.cut and v.n_fg >= 12:
            v.weight = 1.5 if vname == "wrist" else 1.0
            views.append(v)
    if not views:
        return None
    fx, fy = (float(v) for v in fixture_info["fixture_position"][:2])
    fixture = (fx, fy, float(fixture_info["fixture_yaw"]))
    try:
        if kind == "bolt":
            res = classify_bolt(V, part, views, np.asarray(pos, float)[:2], fixture, _nominal_yaw())
            cls, m = _decide(res, BOLT_MARGIN)
        else:
            res = classify_nut(V, part, views, np.asarray(pos, float)[:2])
            cls, m = _decide_nut(res)
    except Exception as exc:  # noqa: BLE001
        _count("errors")
        LAST.append({"kit": cls_name, "error": repr(exc)})
        return None
    dt = 1000.0 * (time.perf_counter() - t0)
    _count("calls")
    _count("ms", dt)
    STATS["ms_max"] = max(STATS.get("ms_max", 0.0), dt)
    rec = {"kit": cls_name, "kind": kind, "pos": [float(v) for v in pos], "classical": pose_hint,
           "views": [v.name for v in views], "tmpl": cls, "margin": round(m, 3), "ms": round(dt, 1),
           "iou": {k: round(v["iou"], 3) for k, v in res.items()}}
    if cls is not None:
        r = res[cls]
        rec["tmpl_pos"] = [round(float(v), 4) for v in r["pos"]]
        rec["tmpl_axis"] = [round(float(v), 4) for v in (r["R"][:, 0] if kind == "bolt" else r["R"][:, 2])]
    LAST.append(rec)
    _CACHE[:] = [c for c in _CACHE[-40:] if not (c["kit"] == cls_name and float(np.linalg.norm(c["xy"] - xy)) < CACHE_M)]
    _CACHE.append({"kit": cls_name, "hint": pose_hint, "xy": xy.copy(), "uses": 0, "res": res, "cls": cls, "rec": rec})
    if defer:
        rec["deferred"] = True
        _count("deferred")
        return None
    return _act(res, cls, kind, part, pos, pose_hint)


def reset_cache() -> None:
    _CACHE.clear()


def _act(res: dict, cls, kind: str, part, pos, pose_hint: str):
    if not acting() or cls is None:
        return None
    r = res[cls]
    if kind == "bolt":
        if cls == pose_hint and cls != "lying":
            return None                        # same class: the classical estimate stands
        if cls == "lying" and pose_hint == "lying":
            return None
        ax = np.asarray(r["R"][:, 0], float)   # tip -> head
        yaw = math.atan2(float(ax[1]), float(ax[0]))
        _count(f"set_{pose_hint}_to_{cls}")
        return np.asarray(r["pos"], float), ax, -ax, yaw, cls
    if cls == pose_hint or (cls == "lying" and pose_hint in ("lying", "flat")):
        if cls == "on_edge":                   # same class: take the finer on-edge axis
            ax = np.asarray(r["R"][:, 2], float)
            return np.asarray(pos, float), ax, ax, math.atan2(float(ax[1]), float(ax[0])), "on_edge"
        return None
    _count(f"set_{pose_hint}_to_{cls}")
    if cls == "on_edge":
        ax = np.asarray(r["R"][:, 2], float)
        p = np.array([float(pos[0]), float(pos[1]), 0.5 * part.across_flats])
        return p, ax, ax, math.atan2(float(ax[1]), float(ax[0])), "on_edge"
    p = np.array([float(pos[0]), float(pos[1]), 0.5 * part.thickness])
    z = np.array([0.0, 0.0, 1.0])
    return p, z, z, float(r.get("yaw", 0.0)), "lying"


def relook_bolt(img: np.ndarray, det, cam, kit_id: str, xy_hint, cur_cls: str, fixture_xyyaw) -> dict | None:
    """Wrist re-look of a bolt resting on the table: lying / standing / leaning from the one close view.
    Returns {"cls": decided class or None, "margin", "iou", "pos", "R"}; recorded in RELOOKS."""
    V = _V()
    part = getattr(V, "KIT_PARTS", {}).get(kit_id)
    if part is None or "bolt" not in KINDS:
        return None
    t0 = time.perf_counter()
    v = _View(V, img, det.xyxy, cam, "wrist")
    if not v.ok or v.cut or v.n_fg < 12:
        return None
    try:
        res = classify_bolt(V, part, [v], xy_hint, fixture_xyyaw, _nominal_yaw())
    except Exception:  # noqa: BLE001
        _count("errors")
        return None
    cls, m = _decide(res, BOLT_MARGIN)
    dt = 1000.0 * (time.perf_counter() - t0)
    _count("relook_calls")
    _count("relook_ms", dt)
    STATS["relook_ms_max"] = max(STATS.get("relook_ms_max", 0.0), dt)
    out = {"cls": cls, "margin": m, "iou": {k: round(r["iou"], 3) for k, r in res.items()}, "ms": round(dt, 1)}
    if cls is not None:
        out["pos"], out["R"] = res[cls]["pos"], res[cls]["R"]
    return out
