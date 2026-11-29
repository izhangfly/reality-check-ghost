# Vendored from rc/oracle/grasp_model.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""learned_grasp: a learned grasp-success scorer for thin washers and small nuts (judge-safe: numpy, cv2, torch).

At the grasp hover (after the wrist re-looks, before the descent) the teacher crops the last wrist frame around the
part's estimated centre and scores N candidate grasps (an xy offset across / along the pads, a depth offset, a yaw
offset and, for soft-closed parts, the soft close depth) with P(held after lift + 10 cm carry, right size by touch).
It takes the best candidate when P(best) - P(nominal) > margin, otherwise the nominal grasp.

Model (TorchScript, <weights>/perception/grasp.ts + grasp.json): forward(crop [B,3,128,128] float (ImageNet-normalised),
ctx [B,NCTX], cand [B,N,NCAND]) -> [B, N + 3]: N candidate logits, then the predicted estimate error (truth minus
estimate, cm, along the nominal grasp frame's x / y; used as a position correction candidate) and a validity logit
(the part within 15 mm of the estimate; a low value = a stale / mis-bound track, nothing to correct here). The crop geometry and the feature encodings below are shared by the
data generator (rc/grasp_data.py) and the runtime, so a training crop and a judge-time crop of one scene are the
same pixels.

Candidate params, in the grasp site frame of the nominal target (x along the pad faces, y the closing direction,
dz along world z, up), metres / radians: dx, dy, dz, dyaw, close_depth (the soft close depth applied; 0 = full close).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

INPUT_PX = 128
STORE_PX = 160              # stored crops cover STORE_PX / INPUT_PX x the model window (train-time jitter)
WINDOW_HALF = 0.045         # m: half side of the square (in the part's plane) the model sees
KITS = ("washer_m12", "washer_m16", "washer_m20", "washer_m33", "nut_m12", "nut_m16", "nut_m20",
        "nut_m24", "nut_m30", "nut_m36")
KITS_V1 = 7                 # lg_v1 data: the first 7 kits only (ctx re-mapped at load)
NCTX = len(KITS) + 3        # kit one-hot, camera height above the part (m, /0.2), state flat / soft-close flags
NCAND = 6                   # dx, dy, dz, dyaw, close_depth (the soft gap under the width; 0 = full close), full flag
SCALE = np.array([0.01, 0.01, 0.002, 0.35, 0.008, 1.0], np.float32)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def in_scope(kit_id: str) -> bool:
    return kit_id in KITS


# ---------------------------------------------------------------------- crop geometry (as rc/seatcheck/model.py)
def _cam_parts(cam):
    if isinstance(cam, dict):
        T = np.asarray(cam["T"], float)
        return T[:3, 3], T[:3, :3], float(cam["fovy"]), int(cam["w"]), int(cam["h"])
    return (np.asarray(cam.pos, float), np.asarray(cam.mat, float), float(cam.fovy_deg), int(cam.width),
            int(cam.height))


def project(cam, pts) -> tuple[np.ndarray, np.ndarray]:
    pos, R, fovy, w, h = _cam_parts(cam)
    pc = (np.atleast_2d(np.asarray(pts, float)) - pos) @ R
    z = -pc[:, 2]
    f = 0.5 * h / math.tan(math.radians(fovy) / 2)
    zs = np.maximum(z, 1e-6)
    return np.stack([w / 2 + f * pc[:, 0] / zs, h / 2 - f * pc[:, 1] / zs], 1), z


def crop_box(cam, centre, half_m: float):
    """Square pixel box (x0, y0, x1, y1) centred on the projected `centre` (world), half side = `half_m` at its depth."""
    pos, R, fovy, w, h = _cam_parts(cam)
    uv, z = project(cam, centre)
    if z[0] < 0.03:
        return None
    f = 0.5 * h / math.tan(math.radians(fovy) / 2)
    r = half_m * f / z[0]
    u, v = uv[0]
    if u < -0.5 * r or v < -0.5 * r or u > w + 0.5 * r or v > h + 0.5 * r:
        return None
    return (float(u - r), float(v - r), float(u + r), float(v + r))


def crop_img(img: np.ndarray, box, out_px: int):
    import cv2
    if box is None:
        return None
    x0, y0, x1, y1 = box
    side = x1 - x0
    if side < 8:
        return None
    s = out_px / side
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    flags = cv2.INTER_LINEAR if s >= 1.0 else cv2.INTER_AREA
    return cv2.warpAffine(img, M, (out_px, out_px), flags=flags, borderMode=cv2.BORDER_CONSTANT)


def wrist_crop(img: np.ndarray, cam, centre_world, store: bool = False):
    """The model crop (INPUT_PX) or the stored crop (STORE_PX, a wider window around the same centre)."""
    if store:
        return crop_img(img, crop_box(cam, centre_world, WINDOW_HALF * STORE_PX / INPUT_PX), STORE_PX)
    return crop_img(img, crop_box(cam, centre_world, WINDOW_HALF), INPUT_PX)


def centre_of_store(crop_store: np.ndarray) -> np.ndarray:
    o = (STORE_PX - INPUT_PX) // 2
    return crop_store[o:o + INPUT_PX, o:o + INPUT_PX]


def cam_height(cam, centre_world) -> float:
    return float(_cam_parts(cam)[0][2] - float(np.asarray(centre_world, float)[2]))


# ---------------------------------------------------------------------- features
def ctx_vec(kit_id: str, cam_h: float, flat: bool = True, soft: bool = False) -> np.ndarray:
    v = np.zeros(NCTX, np.float32)
    if kit_id in KITS:
        v[KITS.index(kit_id)] = 1.0
    v[len(KITS)] = float(cam_h) / 0.2
    v[len(KITS) + 1] = 1.0 if flat else 0.0
    v[len(KITS) + 2] = 1.0 if soft else 0.0
    return v


def cand_vec(c) -> np.ndarray:
    """c = (dx, dy, dz, dyaw, close_depth): the network's input row (scaled)."""
    dx, dy, dz, dyaw, cd = (float(x) for x in c)
    return np.array([dx, dy, dz, dyaw, cd, 1.0 if cd <= 0 else 0.0], np.float32) / SCALE


def candidate_grid(kit_id: str, nominal_close: float) -> np.ndarray:
    """The runtime candidate set (row 0 = nominal): xy offsets on a 3 mm grid out to 6 mm and a 6 mm ring out to
    12 mm, two depths, three yaws for nuts, close-depth variants for soft-closed parts. Rows: (dx, dy, dz, dyaw,
    close_depth)."""
    soft = nominal_close > 0
    rows = [(0.0, 0.0, 0.0, 0.0, float(nominal_close) if soft else 0.0)]
    nut = kit_id.startswith("nut")
    yaws = (0.0, math.radians(-15), math.radians(15)) if nut else (0.0,)
    xy = [(dx, dy) for dx in (-0.006, -0.003, 0.0, 0.003, 0.006) for dy in (-0.006, -0.003, 0.0, 0.003, 0.006)]
    xy += [(dx, dy) for dx in (-0.012, -0.006, 0.0, 0.006, 0.012) for dy in (-0.012, -0.006, 0.0, 0.006, 0.012)
           if max(abs(dx), abs(dy)) > 0.0065]
    for dx, dy in xy:
        for dz in (0.0, 0.0015):
            for dyaw in yaws:
                for cd in ((nominal_close, nominal_close - 0.002, nominal_close + 0.002) if soft else (0.0,)):
                    row = (dx, dy, dz, dyaw, round(float(cd), 4))
                    if row == rows[0] or cd < 0:
                        continue
                    rows.append(row)
    return np.asarray(rows, float)


def correction_candidates(corr_xy: np.ndarray, kit_id: str, nominal_close: float) -> np.ndarray:
    """Candidates centred on the predicted position correction (m, grasp frame): the correction, +-3 mm around it,
    at the nominal depth / yaw / close."""
    cd = float(nominal_close) if nominal_close > 0 else 0.0
    cx, cy = (float(v) for v in np.clip(np.asarray(corr_xy, float), -0.03, 0.03))
    return np.asarray([(cx + dx, cy + dy, 0.0, 0.0, cd) for dx, dy in
                       ((0, 0), (0.003, 0), (-0.003, 0), (0, 0.003), (0, -0.003))], float)


def to_tensor(crops: np.ndarray):
    import torch
    x = (np.asarray(crops, np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ---------------------------------------------------------------------- runtime
class GraspScorer:
    """CPU inference: one crop + context, N candidates -> P(success) per candidate."""

    def __init__(self, net, meta: dict):
        self.net = net
        self.meta = meta

    @classmethod
    def load(cls, path: str | Path) -> "GraspScorer | None":
        import torch
        p = Path(path)
        f = p / "grasp.ts" if p.is_dir() else p
        if not f.is_file():
            return None
        meta_f = f.with_suffix(".json")
        meta = json.loads(meta_f.read_text()) if meta_f.is_file() else {}
        net = torch.jit.load(str(f), map_location="cpu").eval()
        return cls(net, meta)

    def _run(self, crop, ctx, cands):
        import torch
        cv = np.stack([cand_vec(c) for c in cands])[None]
        with torch.inference_mode():
            out = self.net(to_tensor(crop[None]), torch.from_numpy(np.asarray(ctx, np.float32)[None]),
                           torch.from_numpy(cv))[0]
        n = len(cands)
        p = torch.sigmoid(out[:n]).numpy().astype(float)
        corr = out[n:n + 2].numpy().astype(float) * 0.01 if out.shape[0] >= n + 2 else None
        self.last_valid = float(torch.sigmoid(out[n + 2])) if out.shape[0] >= n + 3 else None
        return p, corr

    def score(self, crop: np.ndarray, ctx: np.ndarray, cands: np.ndarray) -> np.ndarray:
        return self._run(crop, ctx, cands)[0]

    def score_full(self, crop: np.ndarray, ctx: np.ndarray, kit_id: str, nominal_close: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """(candidates, P(success), predicted correction m or None): the grid, plus (when the model predicts a
        position correction) the candidates around that correction, scored in a second pass."""
        cands = candidate_grid(kit_id, nominal_close)
        p, corr = self._run(crop, ctx, cands)
        valid = self.last_valid
        if corr is not None and self.meta.get("corr_candidates", True) and (valid is None or valid >= 0.5):
            cc = correction_candidates(corr, kit_id, nominal_close)
            p2, _ = self._run(crop, ctx, cc)
            cands, p = np.concatenate([cands, cc]), np.concatenate([p, p2])
        return cands, p, corr


_SCORER: dict = {}


def scorer() -> GraspScorer | None:
    """$RC_WEIGHTS_DIR/perception/grasp.ts, loaded once (None when absent or broken: the nominal grasp)."""
    if "s" not in _SCORER:
        _SCORER["s"] = None
        try:
            base = Path(os.environ.get("RC_GRASP_WEIGHTS") or (Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
                                                              / "perception" / "grasp.ts"))
            _SCORER["s"] = GraspScorer.load(base)
        except Exception as exc:  # noqa: BLE001  no weights or an old torch: the nominal grasp
            _SCORER["err"] = repr(exc)
    return _SCORER["s"]
