# Vendored from rc/perception/fastener_source.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Cameras -> FastenerState for the teacher line (vendored into submission/teacher/ghost/perception).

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
# (camera-right, camera-up) correction in metres added to wrist re-look positions, per shape (see _wrist_relook)
# Recalibrated 28 Nov 15:50 for the 157.5 deg tool mount (current engine, det_real_v3, 26 stand-ins x seeds 0-3):
# the old values (nut 3.9/2.4, washer 3.8/0 mm) were fitted to the unrotated wrist view and added 5-6 mm.
WRIST_BIAS_M = {"nut": (-0.0018, -0.0003), "washer": (-0.0009, -0.0042)}
# A wrist re-look moves a part only when it disagrees with the current estimate by more than this: since the step-0
# estimate (both tripods + the home wrist view, det_real_v3) is 1.4-6 mm and a single re-look is noisier (sd 3-8 mm),
# the re-look is a change detector (pushed parts, missed grasps), not a refinement. Orientation updates still apply.
RELOOK_MOVE_GATE_M = float(os.environ.get("RC_RELOOK_GATE_M", "0.0"))   # 0 (default) = every re-look moves the part
# Leaning bolts (engine tabletop.lean_pose): on the head against the block's -y face, tip rim on the face, tilted
# tip_over_angle + U(3, 8) deg from vertical. With the fixture known, only the position along the face is free.
TIP_OVER_DEG = {"bolt_m16x50": 26.66, "bolt_m24x70": 28.21, "bolt_m30x100": 25.99}
LEAN_EXTRA_DEG, LEAN_GAP, BLOCK_Y0 = 5.5, 0.0005, -0.115
BLOCK_Y = (-0.115, 0.115)


def lean_face(nominal_yaw: float) -> tuple[np.ndarray, float, tuple[float, float]]:
    """The block face a bolt can lean on: the one facing world -y at the cell's nominal fixture yaw (the engine's
    LEAN_FACE). Returns its outward normal in fixture-local xy, its distance from the origin along that normal and
    its extent along the face. Pack cell (yaw 0): the -y face at y = -0.115. Real cell (-90 deg): the +x face."""
    k = round((-math.pi / 2 - nominal_yaw) / (math.pi / 2)) % 4
    out = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k])
    depth = (BLOCK_X[1], BLOCK_Y[1], -BLOCK_X[0], -BLOCK_Y[0])[k]
    span = BLOCK_Y if k % 2 == 0 else BLOCK_X
    return out, depth, span
LYING_BOLT_ALONG_BIAS = -0.077   # was 0.045 on the unrotated wrist view; residual there now -0.122 of the full length
# Per kit (fraction of the full length), from the same 26-stand-in run: the re-look's along-axis residual differs a
# lot by size (M16 -0.040, M24 -0.117, M30 -0.156 of the full length), so the pooled value mis-corrects both ends.
LYING_BOLT_ALONG_BIAS_KIT = {"bolt_m16x50": 0.005, "bolt_m24x70": -0.072, "bolt_m30x100": -0.111}
# Step-0 (tripod) along-axis bias of lying bolts, est - truth toward the head, metres (calib_norims.json,
# det_real_v3, seeds 0-19; Alex's audit): the estimate sits toward the tip, worst on the M30 (rim fails, lay-down loop).
STEP0_LYING_ALONG_M = {"bolt_m16x50": -0.0016, "bolt_m24x70": -0.0045, "bolt_m30x100": -0.0055}
BOLT_ALONG_FIX = os.environ.get("RC_BOLT_ALONG_FIX", "1") != "0"
# After a release, the detection at the release point (within this radius of the palm) is the released part, whatever
# its label (RC_RELEASE_CLAIM=0 turns it off); and re-looks at raised parts use raised planes (RC_RAISED_PLANES=0).
RELEASE_CLAIM = os.environ.get("RC_RELEASE_CLAIM", "1") != "0"
RELEASE_CLAIM_M = 0.03
RAISED_PLANES = os.environ.get("RC_RAISED_PLANES", "1") != "0"
LYING_ALONG_MOVE_M = 0.025

# Active wrist survey (#117, RC_WRIST_SURVEY=1, default off; read per episode so A/B arms can share a process).
# At step 0, a GOAL part (or its partner) that no wrist view saw is "uncertain" when it was seen by one tripod only, its
# box touches a tripod image edge, it lies beyond SURVEY_FAR_M from the base, or its confidence is low. On step-0
# attribution rows (v4 eval/public, tools/step0_attrib.py) that rule flags 60-88% of the planned goal parts >= 40 mm
# off. The teacher then moves the wrist camera to 2 poses that look at the part's uncertainty region from different
# sides (`state.extra['survey']`); each look is matched by shape (and size) near the tripod ray / the estimate, not
# within 8 cm of the old estimate, and the views are triangulated with the exact FK camera poses.
SURVEY_FAR_M = 0.80
SURVEY_CONF = 0.60
SURVEY_TRUNC_PX = 3.0


_COUNT_WORDS = {"both": 2, "two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
SEARCH_LOOKS = ((0.82, -0.40), (0.82, -0.10), (0.82, 0.20))   # far table end first (world xy of the site)


def instruction_counts(text: str) -> dict:
    """{'bolt': 3} from 'the largest of the three bolts', 'both nuts', 'two washers' (the count the instruction
    names for a family of parts)."""
    import re
    out = {}
    for m in re.finditer(r"\b(both|two|three|four|2|3|4)\s+(?:[a-z0-9-]+\s+){0,2}?(bolts|nuts|washers)\b", text.lower()):
        fam = m.group(2)[:-1]
        out[fam] = max(out.get(fam, 0), _COUNT_WORDS[m.group(1)])
    return out


def survey_mode() -> str:
    """RC_WRIST_SURVEY: '1' = uncertain-part survey + instruction-count search; 'search' = the search only; else off."""
    v = os.environ.get("RC_WRIST_SURVEY", "0")
    return v if v in ("1", "search") else ""


def survey_enabled() -> bool:
    return bool(survey_mode())


def _ray_gap_mid(o1, v1, o2, v2):
    """Closest points of two rays: (midpoint, gap, s1, s2); None when (nearly) parallel."""
    w0 = o1 - o2
    a, b, c = float(v1 @ v1), float(v1 @ v2), float(v2 @ v2)
    d, e = float(v1 @ w0), float(v2 @ w0)
    den = a * c - b * b
    if den < 1e-9:
        return None
    s1, s2 = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = o1 + s1 * v1, o2 + s2 * v2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2)), s1, s2


def _seg_dist(xy, seg) -> float:
    a, b = seg
    ab = b - a
    t = float(np.clip(((xy - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(xy - (a + t * ab)))
# Size re-measurement in the wrist look. Lying-bolt length (M30 measured 118.0 vs 118.7 mm) and, since 28 Nov
# afternoon, flat-nut across-flats from the outline with the calibration below. Uncalibrated (reading compared with
# the raw AF) it moved correctly-sized M30 nuts to hex_m24. Keypoint spacing echoes the detector's belief: unused.
# The detector's own class in the wrist view is NOT a size measurement: the wrist height varies, so apparent size
# doesn't fix the class (v12 called M30 nuts M24 in 18/29 close-ups; the organiser model's 29/30 is a public-task prior).
MEASURE_NUT_SIZE = True
# the outline edge reads small and not quite proportionally (tools/diag_nut_size.py, 136 wrist looks at 0.14/0.22 m,
# true centre: M24 0.914, M30 0.880, M36 0.875 of the across-flats, sd ~6%): reading = gain * AF + offset
NUT_AF_GAIN, NUT_AF_OFFSET = 0.80, 0.0040
MEASURE_WASHER_SIZE = False   # fraction of a lying bolt's full length its wrist estimate sits toward the head
# On-edge nuts (issue #74, flag off by default). The teacher tips an on-edge nut over by pushing its top edge along
# the nut's axis; the axis comes only from the tripods' silhouette search (30 deg steps, 2 views far away: median
# error ~85 deg on the coverage cells) and the wrist re-look never measured it, so most pushes went across the axis
# and rolled the nut instead of tipping it (axis error < 30 deg: 13/14 pushes tipped it; >= 60 deg: 1/22). With the
# flag, the wrist re-look fits the on-edge and the flat nut silhouettes (vision._part_pose_world, 3 deg yaw steps) to
# the foreground of the detection crop: the on-edge axis is the best on-edge fit's; the class follows the better
# fit only when it wins by a margin (below); a nut read on edge is never re-sized from the flat-hexagon
# across-flats reading; and the tripod refreshes keep the measured axis while the nut stays where it was measured.
ONEDGE_FIX = os.environ.get("RC_ONEDGE_FIX", "1") == "1"   # on since sub5 (#105)
ONEDGE_MIN_IOU = 0.45            # an on-edge fit below this says nothing about the axis
ONEDGE_FG_BRIGHTER = os.environ.get("RC_ONEDGE_FG_BRIGHTER", "1") != "0"   # foreground must be brighter than the table
# Re-class margins (IoU), from 166 wrist re-looks on coverage cells x train seeds 100-102: on edge when the on-edge
# fit wins by 0.10 (81% of true on-edge looks, 4% of flat ones), flat when the flat fit wins by 0.05 (28% of flat
# looks, 0% of on-edge ones). Axis error of the on-edge fit there: median 5.8 deg, p90 24 deg (94% under 30).
ONEDGE_TO_EDGE_MARGIN, ONEDGE_TO_FLAT_MARGIN = 0.10, 0.05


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
        self._last_wrist = None
        self._size_votes: dict[str, str] = {}
        self._edge_axis: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # on-edge nut -> (fitted axis, xy) (#74)
        self._open_claim = None   # part -> kit the last wrist measurement favoured (resize needs two)
        self.followup: tuple[str, int] | None = None
        self.followup_steps = 8
        self.stale_steps = 20
        self.log: list[dict] = []

    # ----------------------------------------------------------------- public
    def hint(self, event: str, part: str, step: int) -> None:
        self.pending.append((event, part, step))
        if event in ("grasped", "released"):
            getattr(self, "_sv_lock", set()).discard(part)    # the part moves now: tripods may track it again
        if event == "grasped":
            self.held = part
        elif event == "released" or (event == "hover" and part == self.held):
            self.held = None                     # re-approaching a part means the last grasp didn't hold it

    def update(self, obs: dict[str, Any], step: int):
        new_episode = self.state is None or step == 0 or step < getattr(self.state, "step", 0)
        if new_episode:
            self._size_votes = {}
            self._edge_axis = {}
            self._open_claim = None
            self._full(obs, step, first=True)
        elif self.pending:
            ev, part, _ = self.pending.pop(0)
            self.pending.clear()
            if ev == "hover" and part in self.state.parts:
                if step - self.last_full > self.stale_steps:
                    self._full(obs, step, first=False)          # pushes and missed grasps move parts and flip them
                if not self._wrist_relook(obs, step, part):
                    self._full(obs, step, first=False)          # the part moved (a missed grasp knocks it): find it
                    self._wrist_relook(obs, step, part)
                # second look a few steps into the descent: the arm has re-aimed on the first correction, so the
                # part sits nearer the image centre and larger in it
                self.followup = (part, step + self.followup_steps)
            elif ev == "search" and getattr(self, "_search", None) is not None:
                try:
                    self._search_look(obs, step)
                except Exception as exc:  # noqa: BLE001
                    self.log.append({"step": step, "kind": "survey_error", "error": "search " + repr(exc)[:200]})
            elif ev == "survey":
                if part in self.state.parts and part != self.held:
                    try:
                        self._survey_look(obs, step, part)
                    except Exception as exc:  # noqa: BLE001  a survey hiccup must never stop perception
                        self.log.append({"step": step, "kind": "survey_error", "part": part, "error": repr(exc)[:200]})
            elif ev == "verify":
                self._full(obs, step, first=False)              # re-classify (a seated bolt now stands in its hole)
                if part in self.state.parts and part != self.held:
                    self._wrist_relook(obs, step, part)
            elif ev == "released":
                self.last_full = -10**9          # tripods again next update: the part's pose class may have changed
                before = set(self.state.parts)
                anchor = self._palm_xy(obs)
                self._full(obs, step, first=False)
                if RELEASE_CLAIM and anchor is not None and part in self.state.parts:
                    self._claim_at_release(part, anchor, before, step)
            # "grasped": the teacher tracks the part in the hand; table-plane geometry would be wrong here
        elif self.followup is not None and step >= self.followup[1]:
            part, _ = self.followup
            self.followup = None
            if part in self.state.parts and part != self.held:
                self._wrist_relook(obs, step, part)
        elif step - self.last_full >= self.refresh and self.held is None:
            self._full(obs, step, first=False)
        oc = getattr(self, "_open_claim", None)
        if oc is not None and self.state is not None:
            nm, anc, s0, before0 = oc
            if step - s0 > 60 or nm not in self.state.parts or nm == self.held:
                self._open_claim = None
            elif self.last_full == step:          # a refresh just ran: does a new detection sit at the release point?
                self._claim_at_release(nm, anc, before0, step)
        if self.state is not None and self.state.step != step:
            self.state = replace(self.state, step=step)
        return self._out(self.state)

    def _out(self, st):
        """The state the teacher reads is in the OBSERVATION frame (the engine's robot-base frame on the real cell,
        table at z = -0.187; the teacher's fastener_geom.TABLE_Z). Perception works internally in the cell's world
        frame (table top z = 0), so shift everything by the cell's base offset on the way out. Identity on the
        contestant-pack engine, where the two frames coincide."""
        if st is None:
            return st
        b = self._base_world()
        if not np.any(b):
            return st
        bxy = b[:2]
        parts = {k: replace(v, pos=v.pos - b) for k, v in st.parts.items()}
        seats = {k: replace(s, xy=np.asarray(s.xy, float) - bxy, top_z=s.top_z - b[2], floor_z=s.floor_z - b[2])
                 for k, s in st.seats.items()}
        fx = st.fixture
        fixture = replace(fx, x=fx.x - b[0], y=fx.y - b[1], block_top_z=fx.block_top_z - b[2])
        return replace(st, parts=parts, seats=seats, fixture=fixture, table_z=st.table_z - b[2])

    def _rot(self, shape: str, axis, yaw: float = 0.0) -> np.ndarray:
        """FS.rotation_from_axis, never NaN: for a nut whose axis lies along +-x with yaw 0 the helper's in-plane
        fallback is the zero vector ('cannot convert float NaN to integer' was seen in testing). Retry with a turned yaw,
        then build the frame from world y."""
        with np.errstate(invalid="ignore", divide="ignore"):
            R = self.FS.rotation_from_axis(shape, axis, yaw)
            if np.all(np.isfinite(R)):
                return R
            R = self.FS.rotation_from_axis(shape, axis, yaw + math.pi / 2)
        if np.all(np.isfinite(R)):
            return R
        a = np.asarray(axis, float)
        a = a / (np.linalg.norm(a) or 1.0)
        y = np.array([0.0, 1.0, 0.0]) - a[1] * a
        y = y / (np.linalg.norm(y) or 1.0)
        x = np.cross(y, a)
        return np.column_stack([a, y, np.cross(a, y)]) if shape == "bolt" else np.column_stack([x, y, a])

    def _measure_kit(self, cur, cls, pts, det=None, wh=None) -> str | None:
        """Kit size from keypoint spacing in the wrist view (centre-to-flat = AF/2 for nuts, centre-to-rim = OD/2
        for washers, head-to-tip = full length for lying bolts). Returns a different kit only when the measurement
        clearly favours it (closer by a margin), else None."""
        FS = self.FS
        dims: dict[str, float] = {}
        if MEASURE_NUT_SIZE and cur.shape == "nut" and cls in (FS.FLAT, "") and pts[0] is not None and self._last_wrist is not None:
            # keypoint spacing follows the size the detector believes, so read the outline instead
            img, cam = self._last_wrist
            meas = self._nut_af(img, cam, pts[0], cur.kit.thickness + self.state.table_z)
            if meas is None:
                return None
            for kid, k in FS.KIT.items():
                if k.shape == "nut":
                    dims[kid] = NUT_AF_GAIN * k.across_flats + NUT_AF_OFFSET
        elif MEASURE_WASHER_SIZE and cur.shape == "washer" and cls in (FS.FLAT, "") and pts[0] is not None:
            rs = [float(np.linalg.norm(pts[k][:2] - pts[0][:2])) for k in (1, 2) if pts[k] is not None]
            if not rs:
                return None
            meas = 2.0 * float(np.mean(rs))
            for kid, k in FS.KIT.items():
                if k.shape == cur.shape:
                    dims[kid] = k.across_flats if k.shape == "nut" else k.outer_diameter
        elif cur.shape == "bolt" and cls == FS.LYING and pts[1] is not None and pts[2] is not None:
            if det is not None and wh is not None:
                x0, y0, x1, y1 = det.xyxy
                if x0 < 4 or y0 < 4 or x1 > wh[0] - 4 or y1 > wh[1] - 4:
                    return None          # cut by the image edge (close follow-up looks at a 119 mm bolt): reads short
            meas = float(np.linalg.norm(pts[1] - pts[2]))
            for kid, k in FS.KIT.items():
                if k.shape == "bolt":
                    dims[kid] = k.length + k.head_height
        else:
            return None
        best = min(dims, key=lambda k: abs(dims[k] - meas))
        self.log.append({"kind": "size_meas", "part": cur.name, "cur": cur.kit_id, "meas_mm": round(meas * 1000, 1),
                         "best": best})
        if best == cur.kit_id or cur.kit_id not in dims:
            return None
        e_cur, e_best = abs(dims[cur.kit_id] - meas), abs(dims[best] - meas)
        if e_cur > 1.6 * e_best + 0.003:
            # two looks in a row must agree before a part changes size (one bad look flipped M30 bolts to M24)
            if self._size_votes.get(cur.name) == best:
                return best
            self._size_votes[cur.name] = best
            return None
        self._size_votes.pop(cur.name, None)
        return None

    @staticmethod
    def _nut_af(img: np.ndarray, cam, centre, z_top: float) -> float | None:
        """Across-flats of a flat nut from its outline in the wrist view. Rays are sampled on the nut's top plane
        around the centre; along each of 72 directions the outer edge is the strongest bright-to-dark drop going
        outward (part -> table; the hole's edge goes dark-to-bright). A hexagon's mean edge radius is 0.5245 AF."""
        import cv2
        g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
        h, w = g.shape
        rs = np.arange(0.010, 0.040, 0.0005)
        phis = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        pts = np.stack([np.stack([centre[0] + rs * math.cos(p), centre[1] + rs * math.sin(p), np.full_like(rs, z_top)], 1)
                        for p in phis])                                     # (72, R, 3)
        u, v, depth = cam.project(pts.reshape(-1, 3))
        ok = (depth > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        if ok.mean() < 0.8:
            return None
        vals = cv2.remap(g, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).reshape(len(phis), len(rs))
        d = np.diff(vals, axis=1)                                           # outward intensity change
        edge = []
        for i in range(len(phis)):
            j = int(np.argmin(d[i]))
            if d[i, j] < -8.0:                                              # a real drop, not texture
                edge.append(0.5 * (rs[j] + rs[j + 1]))
        if len(edge) < 36:
            return None
        return float(np.median(edge)) / 0.5245

    @staticmethod
    def _hex_yaw(img: np.ndarray, d, cam, z_top: float) -> float | None:
        """Flat-normal yaw (mod 60 deg) of a nut seen from above, from its outline: image gradients around the rim
        point along the six flat normals, so the circular mean of 6*theta gives the hexagon's phase. The image
        direction is mapped onto the nut's top plane through the wrist camera. None when the outline is weak."""
        import cv2
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in d.xyxy]
        pad = int(0.15 * max(x1 - x0, y1 - y0))
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        g = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        cu = float(d.kpts_xy[0, 0]) - x0 if d.kpts_conf[0] > 0.3 else 0.5 * (x1 - x0)
        cv_ = float(d.kpts_xy[0, 1]) - y0 if d.kpts_conf[0] > 0.3 else 0.5 * (y1 - y0)
        r_out = 0.5 * min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1])
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        rr = np.hypot(xx - cu, yy - cv_)
        wgt = mag * ((rr > 0.6 * r_out) & (rr < 1.15 * r_out))
        if wgt.sum() < 1e-6:
            return None
        th = np.arctan2(gy, gx)
        s = (wgt * np.exp(6j * th)).sum() / wgt.sum()
        if abs(s) < 0.12:
            return None
        phi = np.angle(s) / 6.0                                 # image direction of one flat normal (y down)
        u0, v0 = cu + x0, cv_ + y0
        o0, r0 = cam.unproject_ray(u0, v0)
        o1, r1 = cam.unproject_ray(u0 + 20.0 * math.cos(phi), v0 + 20.0 * math.sin(phi))
        o0, r0, o1, r1 = (np.asarray(v, float) for v in (o0, r0, o1, r1))
        if abs(r0[2]) < 1e-6 or abs(r1[2]) < 1e-6:
            return None
        p0 = o0 + (z_top - o0[2]) / r0[2] * r0
        p1 = o1 + (z_top - o1[2]) / r1[2] * r1
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def _palm_xy(self, obs: dict) -> np.ndarray | None:
        """World xy of the palm (proprio ee_pos is in the base frame): where a part just let go lies."""
        p = (obs.get("proprio") or {}).get("ee_pos")
        try:
            return (np.asarray(p, float)[:3] + self._base_world())[:2]
        except (TypeError, ValueError):
            return None

    def _claim_at_release(self, name: str, anchor: np.ndarray, before: set, step: int) -> None:
        """A part just released is where the hand let it go. If its track wasn't re-seen there (a washer seated on the
        cyan block was read as an M30 nut, so the washer kept its old table position and a phantom nut appeared at
        the seat), the detection nearest the release point takes the released part's identity, and a phantom created
        by this refresh is dropped. Tracked parts of other identities are never taken."""
        parts = dict(self.state.parts)
        cur = parts[name]
        if float(np.linalg.norm(cur.pos[:2] - anchor)) < RELEASE_CLAIM_M:
            return
        cands = [(float(np.linalg.norm(p.pos[:2] - anchor)), k) for k, p in parts.items()
                 if k != name and k not in before and k != self.held]
        cands = [c for c in cands if c[0] < RELEASE_CLAIM_M + 0.005]
        if not cands:
            # not seen yet (the hand still hides the seat from the tripods): put the track where the hand let it go,
            # at the seat's height when that is over a seat, and keep the claim open for the next looks
            pos = np.array([anchor[0], anchor[1], cur.pos[2]])
            k = cur.kit
            for sid, st in self.state.seats.items():
                if sid != "tray" and float(np.linalg.norm(np.asarray(st.xy[:2]) - anchor)) < RELEASE_CLAIM_M:
                    if cur.shape == "washer":
                        pos[2] = st.top_z + 0.5 * k.thickness
                    elif cur.shape == "nut":
                        pos[2] = st.floor_z + 0.5 * k.thickness
                    break
            parts[name] = replace(cur, pos=pos, stamp=step)
            self.state = replace(self.state, parts=parts)
            self._open_claim = (name, anchor.copy(), step, set(before))
            self.log.append({"step": step, "kind": "release_unseen", "part": name,
                             "dist_m": round(float(np.linalg.norm(cur.pos[:2] - anchor)), 3)})
            return
        d, k = min(cands)
        c = parts.pop(k)
        same = c.shape == cur.shape
        parts[name] = replace(cur, pos=c.pos.copy(), R=c.R if same else cur.R,
                              pose_class=c.pose_class if same else cur.pose_class, stamp=step)
        self.state = replace(self.state, parts=parts)
        self._open_claim = None
        self.log.append({"step": step, "kind": "release_claim", "part": name, "took": k, "took_kit": c.kit_id,
                         "moved_m": round(float(np.linalg.norm(cur.pos[:2] - c.pos[:2])), 3)})

    def _nut_fit(self, img: np.ndarray, d, cam, xy, kit_id: str, z_table: float) -> dict | None:
        """Silhouette fit of a nut in the wrist view (#74). Foreground: the detection crop's pixels whose colour differs
        from the crop border's median by > 20 (as the detector's tripod silhouette search) and that are brighter than
        it. Models: the kit nut on edge (yaw 0-177 deg in 3 deg steps, then coordinate ascent in yaw and xy) and lying
        flat (yaw 0-57 deg), rasterised through the wrist camera (vision._rasterize_part_in_crop). Returns the best
        on-edge IoU, its axis (world, horizontal) and xy, and the best flat IoU; None when the crop is cut by the image
        edge or the model is unknown."""
        V = self.V
        part = getattr(V, "KIT_PARTS", {}).get(kit_id)
        if part is None or not hasattr(V, "_rasterize_part_in_crop"):
            return None
        h, w = img.shape[:2]
        bx0, by0, bx1, by1 = (float(v) for v in d.xyxy)
        if bx0 < 3 or by0 < 3 or bx1 > w - 3 or by1 > h - 3:
            return None
        x0, y0 = max(0, int(bx0) - 6), max(0, int(by0) - 6)
        x1, y1 = min(w, int(math.ceil(bx1)) + 6), min(h, int(math.ceil(by1)) + 6)
        if x1 - x0 < 14 or y1 - y0 < 14:
            return None
        patch = np.ascontiguousarray(img[y0:y1, x0:x1]).astype(np.float32)
        ring = np.ones(patch.shape[:2], dtype=bool)
        ring[4:-4, 4:-4] = False
        bg = np.median(patch[ring], axis=0)
        fg = np.zeros((h, w), dtype=bool)
        m = np.linalg.norm(patch - bg[None, None, :], axis=-1) > 20.0
        if ONEDGE_FG_BRIGHTER:
            # the part's own cast shadow and the darker wood grain also differ from the table's median colour; the
            # printed part is lighter than the table, so keep only pixels brighter than it
            m &= patch.mean(axis=-1) > float(bg.mean())
        fg[y0:y1, x0:x1] = m
        box = (x0, y0, x1, y1)

        def iou(ptype: str, x: float, y: float, yaw: float) -> float:
            p, R, _ = V._part_pose_world(part, ptype, x, y, yaw)
            rast = V._rasterize_part_in_crop(part, np.asarray(p, float) + np.array([0.0, 0.0, z_table]), R, cam, box,
                                             pad=2)
            if rast is None:
                return -1.0
            (rx0, ry0, rx1, ry1), pred, _hole = rast
            obs = fg[ry0:ry1, rx0:rx1]
            return float((pred & obs).sum()) / max(float((pred | obs).sum()), 1.0)

        x, y = float(xy[0]), float(xy[1])
        e_sc, e_yaw = max((iou("on_edge", x, y, math.radians(a)), math.radians(a)) for a in range(0, 180, 3))
        if e_sc < 0:
            return None
        for step_xy, step_yaw in ((0.002, math.radians(3.0)), (0.001, math.radians(1.5)),
                                  (0.0005, math.radians(0.75))):
            for _ in range(6):               # coordinate ascent until no move improves the fit
                moved = False
                for dx, dy, dyaw in ((step_xy, 0, 0), (-step_xy, 0, 0), (0, step_xy, 0), (0, -step_xy, 0),
                                     (0, 0, step_yaw), (0, 0, -step_yaw)):
                    sc = iou("on_edge", x + dx, y + dy, e_yaw + dyaw)
                    if sc > e_sc + 1e-6:
                        e_sc, x, y, e_yaw, moved = sc, x + dx, y + dy, e_yaw + dyaw, True
                if not moved:
                    break
        f_sc = max(iou("lying", float(xy[0]), float(xy[1]), math.radians(a)) for a in range(0, 60, 3))
        return {"edge_iou": e_sc, "axis": np.array([math.cos(e_yaw), math.sin(e_yaw), 0.0]), "xy": np.array([x, y]),
                "flat_iou": f_sc}

    def _base_world(self) -> np.ndarray:
        """Observations are in the robot base frame; the policy world adds the cell's base offset (0 on the pack engine)."""
        try:
            from vlm_local.classical import cell  # type: ignore
            return np.asarray(cell.BASE_WORLD, float)
        except Exception:  # noqa: BLE001
            return np.zeros(3)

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
        R = self._rot(shape, axis, yaw)
        pose = str(raw.get("pose", ""))
        cls = {"lying": FS.LYING if shape == "bolt" else FS.FLAT, "standing": FS.STANDING, "leaning": FS.TILTED,
               "on_edge": FS.ON_EDGE}.get(pose, "")
        if BOLT_ALONG_FIX and shape == "bolt" and cls == FS.LYING and kit in STEP0_LYING_ALONG_M:
            a = np.array([R[0, 0], R[1, 0], 0.0])
            if np.linalg.norm(a) > 0.5:
                pos = pos - STEP0_LYING_ALONG_M[kit] * a / np.linalg.norm(a)     # undo the toward-the-tip bias
        return FS.PartState(name, kit, pos, R, cls, float(raw.get("confidence", 0.5)), step,
                            str(raw.get("material") or ""))

    def _lean_face(self):
        return lean_face(float(getattr(getattr(self.V, "_cell", None), "FIXTURE_NOMINAL_YAW", 0.0)))

    def _lean_pose(self, kit, u: float, fixture) -> tuple[np.ndarray, np.ndarray]:
        """(origin, R) of a bolt leaning against the block's lean face at coordinate `u` along it (the engine's
        lean_pose; the -y face in the pack cell, the +x face in the real cell)."""
        yaw = fixture.yaw
        out, depth, _span = self._lean_face()
        c0, s0 = math.cos(yaw), math.sin(yaw)
        n = -np.array([c0 * out[0] - s0 * out[1], s0 * out[0] + c0 * out[1], 0.0])   # horizontal, into the face
        up = np.array([0.0, 0.0, 1.0])
        th = math.radians(TIP_OVER_DEG.get(kit.kit_id, 26.5) + LEAN_EXTRA_DEG)
        c, s = math.cos(th), math.sin(th)
        x = -c * up - s * n                                                # body +x (toward the head): down, away
        z = (n + s * x) / c
        full = kit.length + kit.head_height
        along = np.abs(out[::-1])
        fw = fixture.to_world(*(depth * out + u * along))
        face = np.array([fw[0], fw[1], self.state.table_z if self.state is not None else 0.0])
        out = s * full - c * 0.5 * (kit.across_flats - kit.diameter) + LEAN_GAP
        edge = face - out * n + LEAN_GAP * up
        return edge - 0.5 * full * x - 0.5 * kit.across_flats * z, np.column_stack([x, np.cross(z, x), z])

    def _snap_lean(self, p, fixture):
        """A tilted bolt next to the block's -y face is leaning on it: put it on the engine's lean model."""
        if p.shape != "bolt" or p.cls() != self.FS.TILTED or fixture is None:
            return p
        c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
        dx, dy = p.pos[0] - fixture.x, p.pos[1] - fixture.y
        loc = np.array([c * dx + s * dy, -s * dx + c * dy])               # fixture-local
        out, depth, span = self._lean_face()
        a, d = float(loc @ np.abs(out[::-1])), float(loc @ out) - depth    # along the face; outward distance
        if not (span[0] - 0.02 <= a <= span[1] + 0.02 and -0.01 <= d <= 0.10):
            return p
        u = float(np.clip(a, span[0], span[1]))
        pos, R = self._lean_pose(p.kit, u, fixture)
        return replace(p, pos=pos, R=R, pose_class=self.FS.TILTED)

    def _drop_single_view(self, raws: list) -> list:
        """A part seen by one camera only, within 7 cm of a more confident part of the same shape seen by two or more,
        is the same part read badly (public seed 5: the far wrist view called the M30 nut an on-edge M24, 3.8 cm
        off, and the planner picked it over the three-camera M30 that the height check had down-weighted)."""
        multi = [r for r in raws if len(r.get("views") or []) >= 2]
        out = []
        for r in raws:
            if len(r.get("views") or []) == 1 and r.get("position") is not None:
                xy = np.asarray(r["position"], float)[:2]
                twin = next((m for m in multi if m.get("shape") == r.get("shape") and m.get("position") is not None
                             and float(np.linalg.norm(np.asarray(m["position"], float)[:2] - xy)) < 0.07
                             and float(m.get("confidence", 0)) > float(r.get("confidence", 0))), None)
                if twin is not None:
                    self.log.append({"kind": "dedup_single_view", "kind_est": r.get("kind"), "twin": twin.get("kind"),
                                     "pos": [round(float(v), 3) for v in r["position"]]})
                    continue
            out.append(r)
        return out

    def _clean(self, parts: list) -> list:
        """Down-weight parts whose height is implausible for their pose (a bad triangulation was picked as 'the nut'),
        and merge same-kit detections closer than 4 cm (one bolt reported as lying and as standing), keeping the
        more confident."""
        z0 = self.state.table_z if self.state is not None else 0.0
        FS = self.FS
        scored = []
        for p in parts:
            k, c = p.kit, p.cls()
            if p.shape == "bolt":
                zexp = k.lying_radius if c == FS.LYING else 0.5 * (k.length + k.head_height) * (0.6 if c == FS.TILTED else 1.0)
            elif p.shape == "nut":
                zexp = 0.5 * k.across_flats if c == FS.ON_EDGE else 0.5 * k.thickness
            else:
                zexp = 0.5 * k.thickness
            dz = abs(float(p.pos[2]) - (z0 + zexp))
            # implausible heights (a bad triangulation) lose confidence instead of being deleted: real parts with a
            # poor z estimate stay, but lose to a plausible twin when the planner picks "the nut"
            scored.append(replace(p, confidence=float(p.confidence) * math.exp(-max(0.0, dz - 0.01) / 0.015)))
        parts = scored
        keep: list = []
        for p in sorted(parts, key=lambda q: -q.confidence):
            # same kit within 4 cm, or the same shape within 2.5 cm (one part that two cameras sized differently:
            # the reconstruction clusters detections by class, so an M24/M30 disagreement makes two parts). Parts
            # spawn at least ~4 cm apart centre to centre, so neither merge joins two real parts.
            if any((q.kit_id == p.kit_id and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.04)
                   or (q.shape == p.shape and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.025) for q in keep):
                self.log.append({"kind": "dedup", "kit": p.kit_id, "pos": [round(float(v), 3) for v in p.pos]})
                continue
            keep.append(p)
        return keep

    def _match(self, parts: list, old: dict) -> dict:
        """Give new estimates the names of old parts of the same kit (stable names across looks).

        Pass 1: nearest old part within match_radius. Pass 2: a tracked part that wasn't re-seen near its old spot
        takes an unclaimed detection of the same kit anywhere (a missed grasp knocks parts 10+ cm), so no ghost is
        left behind for the teacher to grasp at. Only leftovers become new names."""
        out, used, claimed = {}, set(), set()
        pairs = sorted(((float(np.linalg.norm(q.pos[:2] - p.pos[:2])), i, name) for i, p in enumerate(parts)
                        for name, q in old.items() if q.kit_id == p.kit_id and name != self.held), key=lambda x: x[0])
        for d, i, name in pairs:                                   # pass 1: near matches, globally nearest first
            if d < self.match_radius and i not in claimed and name not in used:
                out[name] = replace(parts[i], name=name)
                claimed.add(i)
                used.add(name)
        for d, i, name in pairs:                                   # pass 2: moved parts, any distance
            if i not in claimed and name not in used:
                out[name] = replace(parts[i], name=name)
                claimed.add(i)
                used.add(name)
                self.log.append({"kind": "rematched_moved", "part": name, "moved_m": round(d, 3)})
        # pass 3: a part that flipped (on-edge nut pushed flat) can come back with another size label; same shape,
        # within 10 cm of its old spot, keeps its name and its original (multi-view) size
        for name, q in old.items():
            if name in used or name == self.held:
                continue
            cands = [(float(np.linalg.norm(q.pos[:2] - p.pos[:2])), i) for i, p in enumerate(parts)
                     if i not in claimed and p.shape == q.shape]
            if cands:
                d, i = min(cands)
                if d < 0.10:
                    out[name] = replace(parts[i], name=name, kit_id=q.kit_id)
                    claimed.add(i)
                    used.add(name)
                    self.log.append({"kind": "rematched_shape", "part": name, "moved_m": round(d, 3)})
        n_new = max([int(k[1:]) for k in old if k[1:].isdigit()] + [-1]) + 1
        for i, p in enumerate(parts):
            if i not in claimed:
                out[f"p{n_new}"] = replace(p, name=f"p{n_new}")
                n_new += 1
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
        parts = [p for p in (self._part(r, f"n{i}", step) for i, r in enumerate(self._drop_single_view(raw.get("parts", []))))
                 if p is not None]
        parts = self._clean(parts)
        parts = [self._snap_lean(p, fix) for p in parts]
        if not first:
            parts = [p for p in parts if p.pos[2] < 0.25 + self.state.table_z]          # nothing floats
            if self.held is not None:
                # while holding, a part at the gripper is the held one: never let it become a table part. After a
                # release this must NOT apply, or the just-released part keeps its stale pre-grasp pose
                ee = np.asarray((obs.get("proprio") or {}).get("ee_pos") or [9, 9, 9], float) + self._base_world()
                parts = [p for p in parts if float(np.linalg.norm(p.pos - ee)) > 0.07]
        if first:
            named = {f"p{i}": replace(p, name=f"p{i}") for i, p in enumerate(parts)}
            goals, ordered = self._plan(obs, named, seats)
            self.state = self.FS.FastenerState(step, str(obs.get("task_id") or ""), named, seats, fix, goals, ordered)
            self._sv = {}
            self._sv_lock = set()
            if survey_enabled():
                try:
                    self._survey_setup(obs, raw, named, goals)
                except Exception as exc:  # noqa: BLE001
                    self.log.append({"step": step, "kind": "survey_error", "error": repr(exc)[:200]})
        else:
            named = self._match(parts, self.state.parts)
            keep = dict(self.state.parts)
            lock = getattr(self, "_sv_lock", set())
            for k, v in named.items():
                if k in lock and k in self.state.parts and k != self.held \
                        and float(np.linalg.norm(v.pos[:2] - self.state.parts[k].pos[:2])) > 0.04:
                    # surveyed by the wrist (exact camera): the tripods' different (repeated) guess does not move it
                    self.log.append({"step": step, "kind": "survey_lock_keep", "part": k,
                                     "tripod_off_m": round(float(np.linalg.norm(v.pos[:2] - self.state.parts[k].pos[:2])), 3)})
                    continue
                if k != self.held:
                    if ONEDGE_FIX and k in self._edge_axis and v.shape == "nut" and v.cls() == self.FS.ON_EDGE:
                        ax, xy = self._edge_axis[k]
                        if float(np.linalg.norm(v.pos[:2] - xy)) < 0.02:
                            # still on edge where the wrist fit measured it: the tripods' 30-deg axis search
                            # must not undo the measured axis
                            v = replace(v, R=self._rot("nut", ax))
                    keep[k] = v
            self.state = replace(self.state, parts=keep, step=step)
        self.log.append({"step": step, "kind": "full", "n": len(parts)})

    def _plan(self, obs: dict, parts: dict, seats: dict):
        FS = self.FS
        names = list(parts)
        plist = [{"kit": parts[n].kit_id, "shape": parts[n].shape, "pos": tuple(parts[n].pos),
                  "material": parts[n].material or None, "confidence": parts[n].confidence, "pose": parts[n].cls()}
                 for n in names]
        sxyz = {k: (s.xy[0], s.xy[1], s.top_z) for k, s in seats.items()}
        p = self.PL.plan(str(obs.get("instruction") or ""), plist, sxyz)
        goals = []
        for g in p.goals:
            if g.dest.startswith("on:"):
                goals.append(FS.GoalState(names[g.part], "", names[int(g.dest.split(":")[1])]))
            elif g.dest.startswith("over:"):
                goals.append(FS.GoalState(names[g.part], g.dest.split(":", 1)[1]))
            elif g.dest.startswith("through:"):
                _, seat, w = g.dest.split(":")
                goals.append(FS.GoalState(names[g.part], seat, names[int(w)]))
            else:
                goals.append(FS.GoalState(names[g.part], g.dest, pose=getattr(g, "pose", "")))
        self.log.append({"step": 0, "kind": "plan", "goals": [(g.part, g.seat, g.on) for g in goals], "notes": p.notes})
        return goals, bool(p.ordered)

    # ----------------------------------------------------------------- active wrist survey (#117)
    def _survey_setup(self, obs: dict, raw: dict, named: dict, goals: list) -> None:
        """Step 0: pick the uncertain goal parts and their uncertainty regions; publish look targets in state.extra."""
        cams = raw.get("cameras") or {}
        b = self._base_world()
        z0 = self.state.table_z
        order = []
        for g in goals:
            for nm in (g.part, g.on):
                if nm and nm in named and nm not in order:
                    order.append(nm)
        raws = [r for r in (raw.get("parts") or []) if r.get("position") is not None]
        items = []
        for nm in order:
            p = named[nm]
            cands = [(float(np.linalg.norm(np.asarray(r["position"], float)[:2] - p.pos[:2])), i) for i, r in enumerate(raws)
                     if str(r.get("kind")) == p.kit_id]
            if not cands or min(cands)[0] > 0.08:
                continue
            r = raws[min(cands)[1]]
            views = list(r.get("views") or [])
            if "wrist" in views:
                continue
            k_ = p.kit
            rest = (k_.lying_radius if p.cls() == self.FS.LYING else 0.5 * (k_.length + k_.head_height)) \
                if p.shape == "bolt" else 0.5 * (k_.across_flats if p.cls() == self.FS.ON_EDGE else k_.thickness)
            if float(p.pos[2]) - self.state.table_z > rest + 0.02:
                continue                 # resting on the block / in a seat (a partner bolt in its bore): not a table part
            side = [v for v in views if v in ("left", "right")]
            boxes = r.get("xyxy_by_view") or {}
            edge = {}
            for v in side:
                bb, cam = boxes.get(v), cams.get(v)
                if bb is not None and cam is not None:
                    edge[v] = min(bb[0], bb[1], cam.width - bb[2], cam.height - bb[3])
            dist = float(np.linalg.norm(p.pos[:2] - b[:2]))
            conf = float(r.get("confidence", p.confidence))
            why = []
            if len(side) < 2:
                why.append("single_view")
            if any(e < SURVEY_TRUNC_PX for e in edge.values()):
                why.append("truncated")
            if dist > SURVEY_FAR_M:
                why.append("far")
            if conf < SURVEY_CONF:
                why.append("low_conf")
            if not why:
                continue
            # uncertainty region: the ray of the one (or the one untruncated) tripod view, between table height and
            # the top of a standing bolt; else a disc around the estimate
            good = [v for v in side if edge.get(v, 99.0) >= SURVEY_TRUNC_PX]
            seg, rad = None, 0.15
            if len(good) == 1 and (len(side) == 1 or len(good) < len(side)) and good[0] in cams \
                    and good[0] in (r.get("uv_by_view") or {}):
                cam = cams[good[0]]
                o, v = cam.unproject_ray(*[float(x) for x in r["uv_by_view"][good[0]]])
                o, v = np.asarray(o, float), np.asarray(v, float)
                if v[2] < -1e-3:
                    ends = []
                    for zz in (z0 + 0.15, z0 - 0.005):
                        t = (zz - o[2]) / v[2]
                        ends.append((o + max(t, 0.0) * v)[:2])
                    a0, a1 = ends
                    u = a1 - a0
                    L = float(np.linalg.norm(u))
                    if L > 1e-6:
                        u = u / L
                        t0 = float((p.pos[:2] - a0) @ u)
                        lo, hi = max(0.0, t0 - 0.15), min(L, t0 + 0.15)    # the view covers ~+-0.2 m around the look
                        seg, rad = (a0 + lo * u, a0 + hi * u), 0.05
            look = np.array([p.pos[0], p.pos[1], z0 + 0.03])
            self._sv[nm] = {"seg": seg, "rad": rad, "est": p.pos.copy(), "views": [], "why": why, "fixed": False}
            if survey_mode() == "1":
                items.append({"part": nm, "look": [float(x) for x in look - b], "why": why})
        cam0 = None
        try:
            img = _decode((obs.get("images") or {}).get("wrist"))
            h, w = (img.shape[:2] if img is not None else (360, 640))
            c0 = self.D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
            cam0 = ([float(x) for x in np.asarray(c0.pos, float) - b], np.asarray(c0.mat, float).reshape(3, 3).tolist())
        except Exception as exc:  # noqa: BLE001
            self.log.append({"step": 0, "kind": "survey_error", "error": "wrist cam " + repr(exc)[:160]})
        extra = dict(getattr(self.state, "extra", None) or {})
        # instruction-count mismatch: 'the largest of the three bolts' with two bolts tracked -> search the table
        self._search = None
        need = instruction_counts(str(obs.get("instruction") or ""))
        for fam, n in need.items():
            have = sum(1 for q in named.values() if q.shape == fam)
            if have < n:
                self._search = {"shape": fam, "need": n, "have": have}
                extra["search"] = [[float(x - b[0]), float(y - b[1])] for x, y in SEARCH_LOOKS]
                extra["search_found"] = False
                self.log.append({"step": 0, "kind": "survey_search_plan", "shape": fam, "need": n, "have": have})
                break
        extra["survey"] = items if cam0 is not None else []
        extra["wrist_cam0"] = cam0
        self.state = replace(self.state, extra=extra)
        self.log.append({"step": 0, "kind": "survey_plan", "items": [(i["part"], i["why"]) for i in items]})

    def _search_look(self, obs: dict, step: int) -> None:
        """A wrist view of the table region during an instruction-count search: detections of the missing family that
        no tracked part explains become new parts, and the plan is made again with them."""
        info = self._search
        FS = self.FS
        img = _decode((obs.get("images") or {}).get("wrist"))
        det = self.D.get_detector()
        if img is None or det is None:
            return
        h, w = img.shape[:2]
        cam = self.D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
        dets = [d for d in det.predict_views({"wrist": img}).get("wrist", []) if d.kind == info["shape"]]
        parts = dict(self.state.parts)
        z0 = self.state.table_z
        added = []
        for d in sorted(dets, key=lambda d: -float(d.conf)):
            kit = FS.KIT.get(d.class_name)
            if kit is None or float(d.conf) < 0.4:
                continue
            cls0 = FS.LYING if info["shape"] == "bolt" else FS.FLAT
            hyps = self._survey_hyp(d, cam, w, h, kit, info["shape"], cls0)
            if not hyps:
                continue
            c, xy, pts = hyps[0]
            if not (0.30 <= float(xy[0]) <= 0.98 and -0.65 <= float(xy[1]) <= 0.50):
                continue
            if any(q.shape == info["shape"] and float(np.linalg.norm(q.pos[:2] - xy)) < 0.06 for q in parts.values()):
                continue                 # a part we already track
            if info["shape"] == "bolt":
                full = kit.length + kit.head_height
                if c == FS.STANDING:
                    pos, R = np.array([xy[0], xy[1], z0 + 0.5 * full]), self._rot("bolt", np.array([0.0, 0.0, -1.0]))
                else:
                    H, T = pts.get(1), pts.get(2)
                    ax = np.array([H[0] - T[0], H[1] - T[1], 0.0]) if H is not None and T is not None else np.array([1.0, 0, 0])
                    ax = ax / (np.linalg.norm(ax) or 1.0)
                    pos, R = np.array([xy[0], xy[1], z0 + kit.lying_radius]), self._rot("bolt", ax)
            else:
                pos, R = np.array([xy[0], xy[1], z0 + 0.5 * kit.thickness]), self._rot(info["shape"], np.array([0.0, 0.0, 1.0]))
            n_new = max([int(k[1:]) for k in parts if k[1:].isdigit()] + [-1]) + 1
            nm = f"p{n_new}"
            parts[nm] = FS.PartState(nm, kit.kit_id, pos, R, c, 0.9 * float(d.conf), step, "")
            added.append((nm, kit.kit_id, [round(float(v), 3) for v in pos]))
            info["have"] += 1
            if info["have"] >= info["need"]:
                break
        extra = dict(getattr(self.state, "extra", None) or {})
        if added:
            goals, ordered = self._plan(obs, parts, self.state.seats)
            self.state = replace(self.state, parts=parts, goals=goals, ordered=ordered)
        if info["have"] >= info["need"]:
            extra["search_found"] = True
        self.state = replace(self.state, extra=extra)
        self.log.append({"step": step, "kind": "survey_search", "n_dets": len(dets), "added": added,
                         "goals": [(g.part, g.seat, g.on) for g in self.state.goals]})

    def _survey_hyp(self, d, cam, w: int, h: int, kit, shape: str, cls: str) -> list[tuple[str, np.ndarray, dict]]:
        """Single-view hypotheses for one wrist detection: (pose class, origin xy-ish point, keypoint hits)."""
        FS = self.FS
        z0 = self.state.table_z
        out = []

        def cast(k, z):
            if not d.usable_kpt(k, w, h, 0.3):
                return None
            o, v = cam.unproject_ray(float(d.kpts_xy[k, 0]), float(d.kpts_xy[k, 1]))
            o, v = np.asarray(o, float), np.asarray(v, float)
            if abs(v[2]) < 1e-6:
                return None
            t = (z - o[2]) / v[2]
            return o + t * v if t > 0 else None
        if shape == "bolt":
            full = kit.length + kit.head_height
            hy = {FS.LYING: [kit.lying_radius] * 3, FS.STANDING: [kit.head_height + 0.5 * kit.length, 0.0, full]}
            for c, zs in hy.items():
                pts = {k: cast(k, z0 + zs[k]) for k in (0, 1, 2)}
                H, T = pts[1], pts[2]
                if c == FS.LYING:
                    if H is not None and T is not None:
                        L = float(np.linalg.norm(H[:2] - T[:2]))
                        if not (0.45 * full <= L <= 1.4 * full):
                            continue
                        xy = 0.5 * (H[:2] + T[:2])
                    elif pts[0] is not None:
                        xy = pts[0][:2]
                    else:
                        continue
                else:
                    if H is not None and T is not None:
                        if float(np.linalg.norm(H[:2] - T[:2])) > 0.35 * full:
                            continue
                        xy = 0.5 * (H[:2] + T[:2])
                    else:
                        q = next((x for x in (T, pts[0], H) if x is not None), None)
                        if q is None:
                            continue
                        xy = q[:2]
                out.append((c, xy, pts))
        else:
            if shape == "nut" and cls == FS.ON_EDGE:
                zc = 0.5 * kit.across_flats
            else:
                zc = 0.5 * kit.thickness
            q = cast(0, z0 + zc)
            if q is None:
                q = next((x for x in (cast(1, z0 + zc), cast(2, z0 + zc)) if x is not None), None)
            if q is not None:
                out.append((cls, q[:2], {0: q}))
        return out

    def _survey_region(self, sv: dict, xy: np.ndarray) -> float:
        return _seg_dist(xy, sv["seg"]) if sv["seg"] is not None else float(np.linalg.norm(xy - sv["est"][:2]))

    def _survey_claimed(self, name: str, shape: str, xy: np.ndarray, det_kit: str | None = None) -> bool:
        """A detection that sits on another part of the same shape belongs to that part -- unless that part is a
        second (tripod) estimate of this one: same kit as this part and as the detection, and in no goal. Then it is
        a duplicate (one part, two clusters; the plan picked the misplaced one), noted in self._sv_dup."""
        goal_parts = {g.part for g in self.state.goals} | {g.on for g in self.state.goals if g.on}
        cur = self.state.parts[name]
        for k, q in self.state.parts.items():
            if k == name or q.shape != shape:
                continue
            if float(np.linalg.norm(q.pos[:2] - xy)) < 0.03:
                if det_kit is not None and det_kit == cur.kit_id == q.kit_id and k not in goal_parts and k != self.held:
                    self._sv_dup = k
                    continue
                return True
        return False

    def _survey_look(self, obs: dict, step: int, name: str) -> None:
        """One survey view: detect in the wrist image, keep it, and re-solve the part from all views so far."""
        sv = getattr(self, "_sv", {}).get(name)
        if sv is None:
            return
        img = _decode((obs.get("images") or {}).get("wrist"))
        det = self.D.get_detector()
        if img is None or det is None:
            return
        h, w = img.shape[:2]
        cur = self.state.parts[name]
        cam = self.D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
        dets = [d for d in det.predict_views({"wrist": img}).get("wrist", []) if d.kind == cur.shape]
        sv["views"].append((cam, dets, w, h))
        kit, cls0 = cur.kit, cur.cls()
        FS = self.FS
        # candidates of this view: (score, pose class, xy, det, hits)
        cand, support = [], None
        for d in dets:
            hyps = self._survey_hyp(d, cam, w, h, kit, cur.shape, cls0)
            # support: any keypoint of this detection cast at the estimate's own height lands near it, or any pose
            # hypothesis does (a standing bolt seen from above has nearly coincident head/tip keypoints)
            near = [float(np.linalg.norm(xy - cur.pos[:2])) for _c, xy, _p in hyps]
            for k in (0, 1, 2):
                if d.usable_kpt(k, w, h, 0.3):
                    o, v = cam.unproject_ray(float(d.kpts_xy[k, 0]), float(d.kpts_xy[k, 1]))
                    o, v = np.asarray(o, float), np.asarray(v, float)
                    if abs(v[2]) > 1e-6:
                        t = (float(cur.pos[2]) - o[2]) / v[2]
                        if t > 0:
                            near.append(float(np.linalg.norm((o + t * v)[:2] - cur.pos[:2])))
            dn = min(near, default=9.0)
            if dn < 0.05 and (support is None or dn < support):
                support = dn
            for c, xy, pts in hyps:
                r = self._survey_region(sv, xy)
                self._sv_dup = None
                if r > sv["rad"] or self._survey_claimed(name, cur.shape, xy, d.class_name):
                    continue
                if self._sv_dup is not None:
                    pts = dict(pts)
                    pts["dup"] = self._sv_dup
                if d.class_name != cur.kit_id and float(np.linalg.norm(xy - cur.pos[:2])) > 0.05:
                    continue             # a far jump needs a detection of the part's own size
                cand.append((r - (0.01 if d.class_name == cur.kit_id else 0.0), c, xy, d, pts))
        if support is not None and not sv.get("moved"):
            # verify first: the wrist sees the part where the tripods put it, in that pose class -> keep the estimate
            # (the grasp hover re-look refines it). Only an unsupported estimate is replaced.
            sv["supported"] = True
            self.log.append({"step": step, "kind": "survey_look", "part": name, "n_dets": len(dets), "match": "supported",
                             "d_mm": round(1000 * support, 1), "view": len(sv["views"])})
            return
        best = None          # (score, cls, origin xy, z, axis or None, how)
        dup = None
        # multi-view: triangulate this view's candidates with every earlier view's detections
        if len(sv["views"]) >= 2 and cand:
            for c_, (cam2, dets2, w2, h2) in [(None, v) for v in sv["views"][:-1]]:
                for _s, _c, _xy, d, _pts in cand:
                    for d2 in dets2:
                        tri = {}
                        gaps = []
                        for k in (0, 1, 2):
                            if not (d.usable_kpt(k, w, h, 0.3) and d2.usable_kpt(k, w2, h2, 0.3)):
                                continue
                            o1, v1 = cam.unproject_ray(float(d.kpts_xy[k, 0]), float(d.kpts_xy[k, 1]))
                            o2, v2 = cam2.unproject_ray(float(d2.kpts_xy[k, 0]), float(d2.kpts_xy[k, 1]))
                            res = _ray_gap_mid(np.asarray(o1, float), np.asarray(v1, float), np.asarray(o2, float),
                                               np.asarray(v2, float))
                            if res is None or res[2] <= 0 or res[3] <= 0:
                                continue
                            tri[k], g = res[0], res[1]
                            gaps.append(g)
                        if not tri or max(gaps) > 0.02:
                            continue
                        z_rel = {k: float(p[2]) - self.state.table_z for k, p in tri.items()}
                        if min(z_rel.values()) < -0.02 or max(z_rel.values()) > 0.25:
                            continue
                        if cur.shape == "bolt" and 1 in tri and 2 in tri:
                            H, T = tri[1], tri[2]
                            full = kit.length + kit.head_height
                            ht = H - T
                            if not (0.5 * full <= float(np.linalg.norm(ht)) <= 1.5 * full):
                                continue
                            a = ht / float(np.linalg.norm(ht))
                            if -a[2] > 0.8:
                                c = FS.STANDING
                            elif abs(a[2]) < 0.35 and max(z_rel[1], z_rel[2]) < 0.06:
                                c = FS.LYING
                            else:
                                c = FS.TILTED
                            org = T - kit.tip_x * a
                            xy = org[:2]
                        else:
                            k0 = 0 if 0 in tri else next(iter(tri))
                            xy, c, a = tri[k0][:2], cls0, None
                            if cur.shape == "bolt":
                                c = FS.STANDING if z_rel[k0] > 0.6 * kit.length else cls0
                        r = self._survey_region(sv, xy)
                        if r > sv["rad"] + 0.02 or self._survey_claimed(name, cur.shape, xy, d.class_name):
                            continue
                        sc = r + 2.0 * float(np.mean(gaps)) - (0.01 if d.class_name == cur.kit_id else 0.0)
                        if best is None or sc < best[0]:
                            best = (sc, c, xy, a, "tri")
        if best is None and cand:
            # one view cannot tell a lying bolt from a standing one reliably (both keypoint casts can fit): a single
            # view only moves the part, in its current pose class
            # (the other class only when the current one fits nothing in the region; a second view must confirm it)
            same = [t for t in cand if t[1] == cls0] or cand
            sc, c, xy, d, pts = min(same, key=lambda t: t[0])
            best = (sc, c, xy, None, "single")
            dup = pts.get("dup")
        if best is None:
            diag = []
            for d in dets[:6]:
                for c, xy, _p in self._survey_hyp(d, cam, w, h, kit, cur.shape, cls0):
                    diag.append([d.class_name, c, [round(float(v), 3) for v in xy], round(self._survey_region(sv, xy), 3),
                                 self._survey_claimed(name, cur.shape, xy)])
            self.log.append({"step": step, "kind": "survey_look", "part": name, "n_dets": len(dets), "match": None,
                             "diag": diag[:8], "seg": [[round(float(v), 3) for v in q] for q in sv["seg"]] if sv["seg"] is not None else None,
                             "est": [round(float(v), 3) for v in cur.pos]})
            return
        _sc, c, xy, a, how = best
        if how == "tri":
            dup = None
            for k, q in self.state.parts.items():      # a tripod duplicate where the views put the part
                if k != name and q.shape == cur.shape and q.kit_id == cur.kit_id \
                        and float(np.linalg.norm(q.pos[:2] - xy)) < 0.03:
                    gp = {g.part for g in self.state.goals} | {g.on for g in self.state.goals if g.on}
                    if k not in gp and k != self.held:
                        dup = k
        z0 = self.state.table_z
        moved = float(np.linalg.norm(xy - cur.pos[:2]))
        self.log.append({"step": step, "kind": "survey_look", "part": name, "n_dets": len(dets), "match": how,
                         "cls": c, "moved_m": round(moved, 4), "view": len(sv["views"])})
        if how == "single" and moved < 0.03:
            return                     # agrees with the estimate: the hover re-look refines it
        if cur.shape == "bolt":
            full = kit.length + kit.head_height
            if c == FS.STANDING:
                pos = np.array([xy[0], xy[1], z0 + 0.5 * full])
                R = self._rot("bolt", np.array([0.0, 0.0, -1.0]))
            elif c == FS.LYING:
                ax = a if a is not None else cur.R[:, 0]
                axh = np.array([ax[0], ax[1], 0.0])
                if np.linalg.norm(axh) < 0.3:
                    axh = np.array([1.0, 0.0, 0.0])
                axh /= np.linalg.norm(axh)
                pos = np.array([xy[0], xy[1], z0 + kit.lying_radius])
                R = self._rot("bolt", axh)
            else:
                if a is None:
                    pos, R = np.array([xy[0], xy[1], cur.pos[2]]), cur.R
                else:
                    pos, R = np.array([xy[0], xy[1], z0 + 0.5 * full * max(0.2, -float(a[2]))]), self._rot("bolt", a)
        else:
            pos, R = np.array([xy[0], xy[1], cur.pos[2]]), cur.R
        parts = dict(self.state.parts)
        parts[name] = replace(cur, pos=pos, R=R, pose_class=c, stamp=step)
        if dup is not None and dup in parts:
            parts.pop(dup)
            self.log.append({"step": step, "kind": "survey_merge", "part": name, "dropped": dup})
        self.state = replace(self.state, parts=parts)
        sv["fixed"] = sv["fixed"] or how == "tri"
        sv["moved"] = True
        if how == "tri":               # two views agree: the tripods' different guess must not undo it
            if not hasattr(self, "_sv_lock"):
                self._sv_lock = set()
            self._sv_lock.add(name)
        # (the close-up geometry -- keypoint planes, nut fit, hex yaw -- runs at the grasp hover re-look, which now
        # starts near the part)
        self.log.append({"step": step, "kind": "survey_fix", "part": name, "how": how, "cls": c,
                         "from": [round(float(v), 3) for v in cur.pos], "to": [round(float(v), 3) for v in self.state.parts[name].pos]})

    def _wrist_relook(self, obs: dict, step: int, name: str) -> bool:
        """Re-measure one part from the wrist camera alone. The detector's 2D keypoints are cast as rays from the
        wrist camera (pose from the joint readings) onto the plane each keypoint must lie in for the part's current
        pose class: the axis height of a lying bolt, the tip of a standing (head-down) bolt, the mid-plane of a flat
        nut or washer. Leaning bolts keep the multi-view estimate."""
        FS, D = self.FS, self.D
        images = obs.get("images") or {}
        img = _decode(images.get("wrist"))
        if img is None:
            return False
        det = D.get_detector()
        if det is None:
            return False
        h, w = img.shape[:2]
        try:
            dets = det.predict_views({"wrist": img}).get("wrist", [])
            cam = D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
        except Exception as exc:  # noqa: BLE001
            self.log.append({"step": step, "kind": "relook_error", "part": name, "error": repr(exc)})
            return False
        cur = self.state.parts[name]
        kit, cls = cur.kit, cur.cls()
        self._last_wrist = (img, cam)
        # plane height of keypoints 0, 1, 2 for this pose class (world z, table top = 0)
        if cur.shape == "bolt" and cls == FS.LYING:
            zs = [kit.lying_radius] * 3
        elif cur.shape == "bolt" and cls == FS.TILTED:            # leaning: keypoint heights from the current tilt
            az = float(cur.R[2, 0])
            zs = [cur.pos[2] - 0.75 * kit.head_height * az, cur.pos[2] + kit.head_x * az, cur.pos[2] + kit.tip_x * az]
        elif cur.shape == "bolt":                                  # standing on its head: tip (kpt 2) on top
            full = kit.length + kit.head_height
            zs = [kit.head_height + 0.5 * kit.length, 0.0, full]
        elif cur.shape == "nut" and cls == FS.ON_EDGE:
            zs = [0.5 * kit.across_flats] * 3
        else:
            zs = [0.5 * kit.thickness] * 3
        if RAISED_PLANES and not (cur.shape == "bolt" and cls == FS.TILTED):
            # a part resting above the table (washer seated on the block, nut in a pocket, bolt standing in its bore):
            # cast the keypoints onto planes raised by its current height above its table rest (zs[0] is the plane of
            # the reference keypoint at rest on the table)
            rest = {(True, FS.LYING): kit.lying_radius, (True, FS.STANDING): 0.5 * (kit.length + kit.head_height)}
            z_rest = rest.get((cur.shape == "bolt", cls), 0.5 * (kit.across_flats if cls == FS.ON_EDGE else kit.thickness))
            elev = float(cur.pos[2]) - self.state.table_z - z_rest
            if elev > 0.02:
                zs = [z + elev for z in zs]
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
            return False
        d, pts, anchor = best
        pos, R = cur.pos.copy(), cur.R.copy()
        fit, cls0 = None, cls
        if ONEDGE_FIX and cur.shape == "nut" and pts[0] is not None and cur.pos[2] < self.state.table_z + 0.05:
            fit = self._nut_fit(img, d, cam, pts[0][:2], cur.kit_id, self.state.table_z)
            if fit is not None:
                if fit["edge_iou"] > fit["flat_iou"] + ONEDGE_TO_EDGE_MARGIN and fit["edge_iou"] >= ONEDGE_MIN_IOU:
                    cls = FS.ON_EDGE
                elif fit["flat_iou"] > fit["edge_iou"] + ONEDGE_TO_FLAT_MARGIN:
                    cls = FS.FLAT
                if cls != cls0:          # cast the keypoints again onto the new class's mid-plane
                    dz = 0.5 * (kit.across_flats - kit.thickness) * (1.0 if cls == FS.ON_EDGE else -1.0)
                    zs = [z + dz for z in zs]
                    pts = {k: hit(d, k) for k in (0, 1, 2)}
        if cur.shape == "bolt" and cls == FS.LYING:
            H, T = pts[1], pts[2]
            if H is not None and T is not None and np.linalg.norm(H[:2] - T[:2]) > 0.3 * (kit.length + kit.head_height):
                a = np.array([H[0] - T[0], H[1] - T[1], 0.0])
                a /= np.linalg.norm(a)
                R = self._rot("bolt", a)
                # anchor on the midpoint of head-top and tip (body x = -head_height/4): end keypoints drift inward
                # by similar amounts, so the midpoint cancels it (tip-anchored was +8.3 mm toward the head)
                origin = 0.5 * (H + T) + 0.25 * kit.head_height * a
                # residual measured bias: ~4.5% of the full length toward the head (pooled seeds 20-59)
                frac = LYING_BOLT_ALONG_BIAS_KIT.get(cur.kit_id, LYING_BOLT_ALONG_BIAS) if BOLT_ALONG_FIX else LYING_BOLT_ALONG_BIAS
                origin = origin - frac * (kit.length + kit.head_height) * a
                pos = np.array([origin[0], origin[1], cur.pos[2]])

            elif pts[0] is not None:
                k0 = -0.75 * kit.head_height                            # shank_axis_centre in body x
                pos = np.array([pts[0][0] - k0 * R[0, 0], pts[0][1] - k0 * R[1, 0], cur.pos[2]])
            # The along-axis coordinate of one close look is unreliable on the rotated wrist (M30 residual -17 to -20
            # mm, sd ~14 mm: at hover height the 119 mm bolt overflows the image, so an end keypoint is missing and the
            # shank anchor is used): keep the current (multi-view) along coordinate unless the look says the bolt moved
            # more than LYING_ALONG_MOVE_M along its axis. Across-axis position and the axis still update.
            if BOLT_ALONG_FIX:
                ax = np.array([R[0, 0], R[1, 0]])
                if np.linalg.norm(ax) > 0.5:
                    ax = ax / np.linalg.norm(ax)
                    along = float((pos[:2] - cur.pos[:2]) @ ax)
                    if abs(along) < LYING_ALONG_MOVE_M:
                        pos = np.array([pos[0] - along * ax[0], pos[1] - along * ax[1], pos[2]])
        elif cur.shape == "bolt" and cls == FS.TILTED and self._snap_lean(cur, self.state.fixture) is not cur:
            # leaning on the block: the wrist only has to say where along the face; tilt and height are the model's
            hits = [q for q in (pts[0], pts[1], pts[2]) if q is not None]
            pred = {0: cur.pos + (-0.75 * kit.head_height) * cur.R[:, 0], 1: cur.point(kit.head_x), 2: cur.point(kit.tip_x)}
            if hits:
                dxy = np.mean([pts[k][:2] - pred[k][:2] for k in (0, 1, 2) if pts[k] is not None], axis=0)
                moved = replace(cur, pos=np.array([cur.pos[0] + dxy[0], cur.pos[1] + dxy[1], cur.pos[2]]))
                snapped = self._snap_lean(moved, self.state.fixture)
                pos, R = snapped.pos, snapped.R
        elif cur.shape == "bolt" and cls == FS.TILTED:
            H, T = pts[1], pts[2]
            if H is not None and T is not None and np.linalg.norm(H - T) > 0.3 * (kit.length + kit.head_height):
                a3 = (H - T) / np.linalg.norm(H - T)
                R = self._rot("bolt", a3)
                pos = T + (-kit.tip_x) * a3
            else:
                hits = [q for q in (pts[0], H, T) if q is not None]
                if hits:
                    # shift by the mean keypoint offset from where the current pose predicts them
                    pred = {0: cur.pos + (-0.75 * kit.head_height) * cur.R[:, 0], 1: cur.point(kit.head_x),
                            2: cur.point(kit.tip_x)}
                    d = np.mean([pts[k][:2] - pred[k][:2] for k in (0, 1, 2) if pts[k] is not None], axis=0)
                    pos = np.array([cur.pos[0] + d[0], cur.pos[1] + d[1], cur.pos[2]])
        elif cur.shape == "bolt":                                       # standing on its head: average the keypoints
            hits = [q for q in (pts[1], pts[2], pts[0]) if q is not None]  # head on the table, tip on top, mid (3-5 mm each)
            xy = np.mean([q[:2] for q in hits], axis=0) if hits else anchor[:2]
            pos = np.array([xy[0], xy[1], cur.pos[2]])
        else:
            if pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], cur.pos[2]])
            if fit is not None and cls == FS.ON_EDGE and fit["edge_iou"] >= ONEDGE_MIN_IOU and pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], zs[0]])
                R = self._rot("nut", fit["axis"])
                self._edge_axis[name] = (R[:, 2].copy(), pos[:2].copy())
            elif cls != cls0 and pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], zs[0]])
                R = self._rot("nut", np.array([0.0, 0.0, 1.0]), 0.0)
            if cur.shape == "nut" and cls != FS.ON_EDGE and pts[0] is not None:
                yaw = self._hex_yaw(img, d, cam, self.state.table_z + kit.thickness)
                if yaw is None:                                     # weak outline: fall back to the keypoints
                    k = next((pts[i] for i in (1, 2) if pts[i] is not None), None)
                    if k is not None:
                        v = k - pts[0]
                        yaw = math.atan2(v[1], v[0]) - (math.pi / 2 if k is pts[2] else 0.0)
                if yaw is not None:
                    R = self._rot("nut", np.array([0.0, 0.0, 1.0]), yaw)
        # Measured camera-frame bias of the detector's centre keypoint for flat nuts and washers (pack engine, wrist at
        # 0.14-0.22 m, random gripper yaw, tools/test_fastener_source.py --random-yaw): the estimate sits ~3.9 mm
        # toward image-left (and ~2.4 mm image-down for nuts). Undo it in the camera frame so it follows the gripper.
        bias = WRIST_BIAS_M.get(cur.shape) if cls in (FS.FLAT, "") else None
        if bias is not None:
            right, up = np.asarray(cam.mat, float)[:, 0].copy(), np.asarray(cam.mat, float)[:, 1].copy()
            right[2] = up[2] = 0.0
            if np.linalg.norm(right) > 1e-6 and np.linalg.norm(up) > 1e-6:
                pos = pos + bias[0] * right / np.linalg.norm(right) + bias[1] * up / np.linalg.norm(up)
        parts = dict(self.state.parts)
        new_kit = self._measure_kit(cur, cls, pts, d, (w, h)) or cur.kit_id
        if ONEDGE_FIX and cur.shape == "nut" and (cls == FS.ON_EDGE or fit is None or fit["edge_iou"] >= fit["flat_iou"]):
            new_kit = cur.kit_id          # the across-flats reading assumes a flat hexagon: not one that may be on edge
        if float(np.linalg.norm(pos[:2] - cur.pos[:2])) < RELOOK_MOVE_GATE_M:
            pos = cur.pos.copy()          # agrees with the current estimate: keep the (better) multi-view position
        parts[name] = replace(cur, pos=pos, R=R, kit_id=new_kit, stamp=step, confidence=max(cur.confidence, float(d.conf)))
        if cls != cls0:
            parts[name] = replace(parts[name], pose_class=cls)
            if cls != FS.ON_EDGE:
                self._edge_axis.pop(name, None)
            self.log.append({"step": step, "kind": "nut_reclass", "part": name, "from": cls0, "to": cls,
                             "edge_iou": round(fit["edge_iou"], 3), "flat_iou": round(fit["flat_iou"], 3)})
        goals = self.state.goals
        if new_kit != cur.kit_id:
            # a "matching" seat follows the measured size: bolt -> bore_mNN, nut -> hex_mNN
            size = new_kit.split("_m")[1].split("x")[0]
            prefix = {"bolt": "bore_m", "nut": "hex_m"}.get(cur.shape)
            goals = [replace(g, seat=f"{prefix}{size}") if (g.part == name and prefix and g.seat.startswith(prefix)
                                                            and f"{prefix}{size}" in self.state.seats) else g for g in goals]
            self.log.append({"step": step, "kind": "resized", "part": name, "from": cur.kit_id, "to": new_kit,
                             "goals": [(g.part, g.seat) for g in goals]})
        self.state = replace(self.state, parts=parts, goals=goals)
        self.log.append({"step": step, "kind": "relook", "part": name, "moved_m": round(float(np.linalg.norm(pos[:2] - cur.pos[:2])), 4),
                         "wrist_cls": d.class_name, "wrist_conf": round(float(d.conf), 3), "kit": cur.kit_id,
                         **({"fit": {"edge_iou": round(fit["edge_iou"], 3), "flat_iou": round(fit["flat_iou"], 3),
                                     "axis": [round(float(v), 3) for v in fit["axis"]]}} if fit is not None else {})})
        return True


# ------------------------------------------------------------------- simulator adapter (dev and evaluation only)
class CellPerceptionSource:
    """StateSource for the teacher's sim runner: builds the /act-style request from a TabletopCell each update.

    Names: the sim harness (collision checks) addresses parts by engine name, so at step 0 every perceived part is
    matched to the nearest engine part of the same kit (unique, within 8 cm) and reported under that name. Names are
    labels only: poses, sizes and goals all still come from perception. Hints are translated back."""

    def __init__(self, cell, refresh: int = 60, jpeg_quality: int = 90):
        try:            # sim only (dev/eval harness); guarded so the judge-time copy never needs the monorepo
            from rc.common.types import obs_to_envelope
        except ImportError as exc:
            raise RuntimeError("CellPerceptionSource needs the repo's rc.common (simulator harness only)") from exc
        self.cell = cell
        self.est = Estimator(refresh=refresh)
        self._env = obs_to_envelope
        self.q = jpeg_quality
        self._step = -1
        self._state = None
        self.to_engine: dict[str, str] = {}
        self.to_perc: dict[str, str] = {}

    def _names(self, st) -> None:
        e = self.cell.env
        truth = []
        for n, tp in e._parts.items():
            pos, _ = e.part_pose(n)
            if pos[2] > -0.1:
                truth.append((n, tp.part.part_id, np.asarray(pos, float)))
        used = set()
        pairs = sorted(((float(np.linalg.norm(p.pos[:2] - tpos[:2])), pn, tn) for pn, p in st.parts.items()
                        for tn, kit, tpos in truth if kit == p.kit_id), key=lambda x: x[0])
        for d, pn, tn in pairs:
            if d < 0.08 and pn not in self.to_engine and tn not in used:
                self.to_engine[pn], self.to_perc[tn] = tn, pn
                used.add(tn)

    def _rename(self, st):
        m = self.to_engine
        if not m:
            return st
        parts = {m.get(k, k): replace(v, name=m.get(k, k)) for k, v in st.parts.items()}
        goals = [replace(g, part=m.get(g.part, g.part), on=m.get(g.on, g.on) if g.on else g.on) for g in st.goals]
        ex = getattr(st, "extra", None)
        if ex and ex.get("survey"):
            ex = dict(ex)
            ex["survey"] = [dict(i, part=m.get(i["part"], i["part"])) for i in ex["survey"]]
            return replace(st, parts=parts, goals=goals, extra=ex)
        return replace(st, parts=parts, goals=goals)

    def observe(self, step: int):
        if step == self._step and self._state is not None:
            return self._state
        fu = self.est.followup
        need = (self._state is None or step == 0 or bool(self.est.pending) or step - self.est.last_full >= self.est.refresh
                or (fu is not None and step >= fu[1]))   # (verify/hover hints arrive through pending)
        if need:
            obs = self._env(self.cell.observe(), "cell", cameras=("wrist", "left", "right"), goal_camera="goal",
                            jpeg_quality=self.q)
            obs["step"] = step
            st = self.est.update(obs, step)
            if step == 0 or not self.to_engine:
                self.to_engine, self.to_perc = {}, {}
                self._names(st)
            self._state = self._rename(st)
        else:
            self._state = replace(self._state, step=step)
        self._step = step
        return self._state

    def hint(self, event: str, part: str, step: int) -> None:
        self.est.hint(event, self.to_perc.get(part, part), step)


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
