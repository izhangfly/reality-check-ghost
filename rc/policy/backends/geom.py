"""geom: scripted baseline. Grounding masks on one calibrated camera -> object positions on the
table plane -> IK waypoints (hover, descend, close, lift, carry, lower, open, retreat).

Same idea as the organisers' best rehearsal pipeline (segment the overhead view, map to the table,
follow the oracle's waypoints), re-implemented on GHOST grounding and a calibrated pinhole camera
instead of colour thresholds and a fitted affine. Plan B if scripted policies are allowed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..kin import Kinematics
from ..util import log
from .base import Backend, Prediction

OPEN, CLOSED = 1.0, 0.0

PHASE_OF = {"reveal": "approach", "top": "approach", "hover": "approach", "descend": "pre_grasp",
            "close": "gripper_event", "lift": "approach", "carry": "transport", "lower": "place",
            "open": "release", "retreat": "approach", "tip_start": "pre_grasp", "tip_push": "place",
            "done": "done"}


def task_kind(task_id: str, instruction: str) -> str:
    text = f"{task_id or ''} {instruction or ''}".lower()
    if "stack" in text:
        return "stack"
    if any(w in text for w in ("tip", "knock", "topple", "push over", "tilt")):
        return "tip"
    if any(w in text for w in ("place", "put ", "into", "onto", " on the", "bin", "move")):
        return "place"
    if "pick" in text:
        return "pick"
    if any(w in text for w in ("lift", "raise", "pick up")):
        return "lift"
    return "auto"


def mask_centroid(mask: np.ndarray | None, min_pixels: int) -> tuple[np.ndarray, int] | None:
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n < min_pixels:
        return None
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()], dtype=np.float64), n


def pixel_to_plane(uv: np.ndarray, mask_shape: tuple[int, int], calib: dict[str, Any], z_plane: float,
                   T_base_world: np.ndarray | None = None) -> np.ndarray | None:
    """Back-project pixel uv (in a mask of mask_shape=(h, w)) onto the plane z=z_plane (base frame)."""
    K = np.asarray(calib["K"], dtype=np.float64)
    T = np.asarray(calib["T_world_cam"], dtype=np.float64)
    w = float(calib.get("w", mask_shape[1]))
    h = float(calib.get("h", mask_shape[0]))
    u = (uv[0] + 0.5) * w / mask_shape[1] - 0.5
    v = (uv[1] + 0.5) * h / mask_shape[0] - 0.5
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if str(calib.get("convention", "opencv")).lower() == "opengl":
        d_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    else:
        d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    if T_base_world is not None:
        T = np.asarray(T_base_world, dtype=np.float64) @ T
    R, t = T[:3, :3], T[:3, 3]
    d = R @ d_cam
    if abs(d[2]) < 1e-9:
        return None
    s = (z_plane - t[2]) / d[2]
    if s <= 0:
        return None
    return t + s * d


class GeomBackend(Backend):
    name = "geom"
    needs_grounding = True

    def load(self, weights_dir: Path, device: str, cfg: Any) -> None:
        self.cfg = cfg
        xml = None
        if cfg.kin.xml:
            for base in (Path(weights_dir), Path(__file__).resolve().parents[1] / "assets"):
                if (base / cfg.kin.xml).is_file():
                    xml = base / cfg.kin.xml
                    break
            if xml is None:
                log(f"geom: kin xml {cfg.kin.xml!r} not found; using the builtin DH model")
        self.kin = Kinematics(xml, cfg.kin)
        cam = cfg.geom.camera
        if cam not in cfg.calibration:
            log(f"geom: no calibration for camera {cam!r}; the backend will hold until one is given")

    # ------------------------------------------------------------------ perception -> world
    def _locate(self, grounding: Any, which: str, z_plane: float) -> np.ndarray | None:
        """Mask centroid projected onto the plane z = z_plane. The configured camera (overhead) first; when its
        mask is missing (SAM 3 miss, or the arm hides the object), the median of the side cameras' projections."""
        g = self.cfg.geom
        if grounding is None:
            return None
        masks = getattr(grounding, which, {}) or {}
        order = [g.camera] + [c for c in ("left", "right") if c != g.camera]
        hits, areas = [], []
        for cam in order:
            calib = self.cfg.calibration.get(cam)
            c = mask_centroid(masks.get(cam), g.min_pixels)
            if calib is None or c is None:
                continue
            p = pixel_to_plane(c[0], np.asarray(masks[cam]).shape[:2], calib, z_plane, calib.get("T_base_world"))
            if p is None:
                continue
            if cam == g.camera:                      # the main camera wins when it sees the object
                self._last_area = c[1]
                return p
            hits.append(p)
            areas.append(c[1])
        if not hits:
            return None
        self._last_area = int(min(areas))            # side views rank below a clear overhead view
        return np.median(np.asarray(hits), axis=0)

    def _waypoints(self, kind: str, tgt: np.ndarray, dst: np.ndarray | None) -> list[tuple[str, np.ndarray, float, int]]:
        g = self.cfg.geom
        z0 = g.table_z
        wp: list[tuple[str, np.ndarray, float, int]] = []
        add = lambda name, x, y, z, grip, dwell: wp.append((name, np.array([x, y, z], dtype=np.float64), grip, dwell))
        tx, ty = float(tgt[0]), float(tgt[1])
        if kind == "tip":
            add("tip_start", tx + g.tip_start[0], ty + g.tip_start[1], z0 + g.tip_start[2], CLOSED, 2)
            add("tip_push", tx + g.tip_end[0], ty + g.tip_end[1], z0 + g.tip_end[2], CLOSED, 10)
            add("retreat", tx + g.tip_end[0], ty + g.tip_end[1], z0 + g.retreat_dz, CLOSED, 2)
            return wp
        add("top", tx, ty, z0 + g.top_dz, OPEN, 1)
        add("hover", tx, ty, z0 + g.hover_dz, OPEN, 2)
        add("descend", tx, ty, z0 + g.grasp_dz, OPEN, 3)
        add("close", tx, ty, z0 + g.grasp_dz, CLOSED, g.dwell_close)
        add("lift", tx, ty, z0 + g.lift_dz, CLOSED, 4)
        if kind in ("place", "stack", "pick") and dst is not None:
            extra = g.stack_extra if kind == "stack" else 0.0
            dx, dy = float(dst[0]), float(dst[1])
            add("carry", dx, dy, z0 + extra + g.lift_dz, CLOSED, 3)
            add("lower", dx, dy, z0 + extra + g.place_dz, CLOSED, 4)
            add("open", dx, dy, z0 + extra + g.place_dz + g.release_dz, OPEN, g.dwell_open)
            add("retreat", dx, dy, z0 + extra + g.retreat_dz, OPEN, 2)
        return wp

    # ------------------------------------------------------------------ main
    def predict(self, batch: dict[str, Any]) -> Prediction:
        g = self.cfg.geom
        ep = batch["episode"]
        st = ep.setdefault("geom", {"locked": False, "tgt": [], "dst": [], "wps": [], "i": 0, "arrived": None,
                                    "kind": task_kind(batch.get("task_id", ""), batch.get("instruction", ""))})
        step = int(batch["step"])
        q_cmd = np.asarray(batch["q_cmd"], dtype=np.float64)[:6]
        q_meas = np.asarray(batch["proprio"].joint_pos, dtype=np.float64)[:6]
        grounding = batch.get("grounding")

        if batch.get("slip") and st["locked"] and st["wps"] and st["i"] > 3:
            log(f"geom: slip at step {step}; regrasp from hover")
            st.update(locked=False, i=1, arrived=None, tgt=[], wps=[])

        # localise (until locked at the descend stage), median over the observations so far
        if not st["locked"]:
            t = self._locate(grounding, "target", g.table_z + g.target_plane_dz)
            if t is not None:
                st["tgt"] = (st["tgt"] + [t.tolist()])[-5:]
            noun = str(getattr(grounding, "destination_name", "") or "").lower().replace("_", " ").split()
            dz = g.dest_plane_by_noun.get(noun[-1], g.target_plane_dz) if noun else g.target_plane_dz
            d = self._locate(grounding, "destination", g.table_z + dz)   # a plate is far lower than a cup centre
            if d is not None:
                # keep the least-occluded views: the arm covers part of the destination before the grasp, which
                # pulls the visible centroid away from it (seen in MockCell: 4.5 cm on cup_place)
                st.setdefault("dst_area", [])
                st["dst"] = st["dst"] + [d.tolist()]
                st["dst_area"] = st["dst_area"] + [int(getattr(self, "_last_area", 0))]
                if len(st["dst"]) > 12:
                    keep = np.argsort(st["dst_area"])[-12:]
                    st["dst"] = [st["dst"][i] for i in sorted(keep)]
                    st["dst_area"] = [st["dst_area"][i] for i in sorted(keep)]
            if st["tgt"]:
                kind = st["kind"]
                if kind == "auto":
                    kind = "place" if st["dst"] else "lift"
                tgt = np.median(np.asarray(st["tgt"]), axis=0)
                if st["dst"]:
                    top = np.argsort(st.get("dst_area", [0] * len(st["dst"])))[-3:]    # the 3 most visible looks
                    dst = np.median(np.asarray(st["dst"])[top], axis=0)
                else:
                    dst = None
                i = st["i"]
                st["wps"] = self._waypoints(kind, tgt, dst)
                st["i"] = min(i, len(st["wps"]) - 1)

        if not st["wps"]:
            name, pos, grip, dwell = "reveal", np.asarray(g.reveal_xyz, dtype=np.float64), OPEN, 1
        elif st["i"] >= len(st["wps"]):
            last = st["wps"][-1]
            name, pos, grip, dwell = "done", last[1], last[2], 1
        else:
            name, pos, grip, dwell = st["wps"][st["i"]]

        # arrival + dwell from the MEASURED pose, then advance
        tcp = self.kin.fk_pos(q_meas)
        arrived = (np.linalg.norm(tcp[:2] - pos[:2]) < g.arrive_xy and abs(tcp[2] - pos[2]) < g.arrive_z)
        # stalled near the waypoint (contact stops the arm short of it): count it as arrived, or the
        # baseline waits forever with the gripper open (seen in MockCell: 0/20, never closed)
        prev = st.get("tcp_prev")
        still = prev is not None and float(np.linalg.norm(tcp - np.asarray(prev))) < g.stall_eps
        st["still"] = st.get("still", 0) + 1 if still else 0
        st["tcp_prev"] = tcp.tolist()
        if (not arrived and st["still"] >= g.stall_steps
                and np.linalg.norm(tcp[:2] - pos[:2]) < 2 * g.arrive_xy and tcp[2] - pos[2] < 0.06):
            arrived = True
        if st["wps"] and name != "done":
            if arrived:
                if st["arrived"] is None:
                    st["arrived"] = step
                if step - st["arrived"] >= dwell:
                    st["i"] += 1
                    st["arrived"] = None
                    if name in ("descend", "tip_start"):
                        st["locked"] = True
                    if st["i"] < len(st["wps"]):
                        name, pos, grip, dwell = st["wps"][st["i"]]
                    else:
                        name = "done"
            else:
                st["arrived"] = None

        q_goal, err = self.kin.ik(q_cmd, pos, iters=g.ik_iters, orient_gain=g.ik_orient_gain)
        if err > 0.02:
            log(f"geom: IK residual {err:.3f} m for {name} {np.round(pos, 3).tolist()}", key="geom_ik", every=2.0)
        T = max(1, int(g.horizon))
        diff = q_goal - q_cmd
        k = np.arange(1, T + 1, dtype=np.float64)[:, None] * g.step_rad
        traj = q_cmd + np.sign(diff) * np.minimum(np.abs(diff), k)
        targets = np.concatenate([traj, np.full((T, 1), grip)], axis=1)
        return Prediction(targets, {"phase": PHASE_OF.get(name, "approach"),
                                    "info": {"wp": name, "i": st["i"], "locked": st["locked"],
                                             "tgt": [round(x, 3) for x in pos.tolist()]}})
