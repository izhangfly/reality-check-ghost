"""Refine the fixture pose from the seat rims in the wrist view (real cell), against simulator truth.

Start: the detector's seat keypoints in the step-0 wrist view, cast onto the seat-top plane and fitted rigidly
(`reconstruct_fixture`, ~7 mm, worst seat ~11 mm: the keypoints are 2-8 px off). The wrist camera pose is exact
(forward kinematics), so each seat mouth can be located in the image: project a circle of candidate radius on the
seat-top plane around candidate centres (+-10 mm) and pick the centre where the image gradient along the rim is
strongest. Then fit the fixture rigidly to the refined seats. Prints origin, yaw and worst-seat errors.

    RC_WEIGHTS_DIR=$RC_STORE/weights/det_real_v1 python tools/diag_seat_refine.py --seeds 0-9
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def grad_image(img: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def sample(G: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = G.shape
    ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    ui, vi = np.clip(u, 0, w - 2), np.clip(v, 0, h - 2)
    u0, v0 = np.floor(ui).astype(int), np.floor(vi).astype(int)
    a, b = ui - u0, vi - v0
    val = (G[v0, u0] * (1 - a) * (1 - b) + G[v0, u0 + 1] * a * (1 - b) + G[v0 + 1, u0] * (1 - a) * b
           + G[v0 + 1, u0 + 1] * a * b)
    return np.where(ok, val, 0.0)


def refine_seat(G, cam, c_xy, z, radii, span=0.010, step=0.001, n_rim=64):
    """Centre (world xy) of the rim of one of `radii` that best follows image edges near c_xy."""
    phi = np.linspace(0, 2 * math.pi, n_rim, endpoint=False)
    best = (-1.0, c_xy, radii[0])
    for s, st in ((span, step), (2 * step, step / 4)):
        cx = best[1][0] + np.arange(-s, s + 1e-9, st) if st != step else c_xy[0] + np.arange(-s, s + 1e-9, st)
        cy = best[1][1] + np.arange(-s, s + 1e-9, st) if st != step else c_xy[1] + np.arange(-s, s + 1e-9, st)
        gx, gy = np.meshgrid(cx, cy, indexing="ij")
        cand = np.stack([gx.ravel(), gy.ravel()], 1)
        for r in radii:
            pts = np.concatenate([cand[:, None, 0:1] + r * np.cos(phi)[None, :, None],
                                  cand[:, None, 1:2] + r * np.sin(phi)[None, :, None],
                                  np.full((len(cand), n_rim, 1), z)], 2).reshape(-1, 3)
            u, v, d = cam.project(pts)
            sc = sample(G, u, v).reshape(len(cand), n_rim).mean(1)
            k = int(np.argmax(sc))
            if sc[k] > best[0]:
                best = (float(sc[k]), cand[k].copy(), r)
    return best[1], best[2], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--calib-out", default="", help="write per-seat world-xy biases (refined - truth) to this JSON")
    ap.add_argument("--bias", default="", help="per-seat bias JSON to subtract before the rigid fit")
    a = ap.parse_args()
    import json
    BIAS = {k: np.asarray(v, float) for k, v in json.loads(Path(a.bias).read_text()).items()} if a.bias else {}
    from eval_fastener import limit_threads, parse_seeds
    limit_threads()
    from rc.common.types import obs_to_envelope
    from rc.sim.tabletop_env import TabletopCell
    from vlm_local.classical import detector as D  # type: ignore
    from vlm_local.classical import vision as V  # type: ignore
    det = D.get_detector()
    cell = TabletopCell()
    rows = []
    PER: dict[str, list] = {}
    DIFF: dict[str, list] = {}
    for task in a.tasks.split(","):
        for seed in parse_seeds(a.seeds):
            obs = cell.reset(task, seed)
            e = cell.env
            fp = e.fixture_pose
            req = obs_to_envelope(obs, "r", cameras=("wrist",), goal_camera=None)
            img = V._decode_image(req["images"]["wrist"])
            cam = D.build_nominal_cameras(req, {"wrist": img})["wrist"]
            fx = [d for d in det.predict_views({"wrist": img}).get("wrist", []) if d.kind == "fixture"]
            if not fx:
                print(task, seed, "no fixture detection")
                continue
            kp = D.reconstruct_fixture({"wrist": max(fx, key=lambda d: d.conf)}, {"wrist": cam}, det.fixture_kpt_seats,
                                       det.fixture_seat_spec)
            seats0, meta = V._seats_from_fixture_pose(kp["fixture_position"][0], kp["fixture_position"][1], kp["fixture_yaw"])
            G = grad_image(img)
            local, world, wts = [], [], []
            spec = det.fixture_seat_spec
            for sid in det.fixture_kpt_seats.values():
                m = meta[sid]
                if m["kind"] == "hole_vertical":
                    r0 = 0.5 * m["diameter"]
                    radii = [r0, r0 + 0.004, r0 + 0.008]          # bore edge, mid-chamfer, chamfer mouth
                else:
                    af = m["across_flats"]
                    radii = [0.5 * af, 0.5245 * af, af / math.sqrt(3) * 0.97]
                c, r, sc = refine_seat(G, cam, np.asarray(seats0[sid][:2], float), 0.115, radii)
                DIFF.setdefault(sid, []).append(c - np.asarray(e.seats[sid].xy, float))
                c = c - BIAS.get(sid, np.zeros(2))
                PER.setdefault(sid, []).append((1000 * float(np.linalg.norm(c - np.asarray(e.seats[sid].xy, float))),
                                                radii.index(r)))
                local.append(spec[sid][0])
                world.append(c)
                wts.append(1.0)
            fx2, fy2, fyaw2, res = D._fit_rigid_2d(np.asarray(local), np.asarray(world), np.asarray(wts))
            seats2, _ = V._seats_from_fixture_pose(fx2, fy2, fyaw2)
            true = {sid: np.asarray(st.xy, float) for sid, st in e.seats.items() if sid != "tray"}
            out = {}
            for key, (x, y, yaw, ss) in {"kpts": (kp["fixture_position"][0], kp["fixture_position"][1], kp["fixture_yaw"], seats0),
                                         "rims": (fx2, fy2, fyaw2, seats2)}.items():
                worst = max(1000 * float(np.linalg.norm(np.asarray(ss[s][:2]) - xy)) for s, xy in true.items())
                out[key] = (1000 * math.hypot(x - fp.x, y - fp.y),
                            abs(math.degrees(math.atan2(math.sin(yaw - fp.yaw), math.cos(yaw - fp.yaw)))), worst)
            rows.append(out)
            print(task, seed, " | ".join(f"{k} origin {v[0]:5.1f}mm yaw {v[1]:4.1f}deg worst seat {v[2]:5.1f}mm" for k, v in out.items()),
                  f"| rim residual max {1000 * float(np.max(res)):.1f}mm", flush=True)
    if a.calib_out:
        bias = {sid: np.mean(v, axis=0).tolist() for sid, v in DIFF.items()}
        Path(a.calib_out).write_text(json.dumps(bias, indent=1))
        print("bias (mm):", {k: [round(1000 * x, 1) for x in v] for k, v in bias.items()},
              "sd (mm):", {k: round(1000 * float(np.std(np.asarray(v), axis=0).max()), 1) for k, v in DIFF.items()})
    for sid, v in sorted(PER.items()):
        v = np.array(v)
        print(f"  {sid:9s} refined centre error median {np.median(v[:, 0]):4.1f} mm, max {v[:, 0].max():4.1f}; radius picks {np.bincount(v[:, 1].astype(int), minlength=3)}")
    for key in ("kpts", "rims"):
        v = np.array([r[key] for r in rows])
        print(f"{key:5s} origin median {np.median(v[:, 0]):5.1f} mm, yaw {np.median(v[:, 1]):4.2f} deg, worst seat median "
              f"{np.median(v[:, 2]):5.1f} mm (p90 {np.percentile(v[:, 2], 90):5.1f}, max {v[:, 2].max():5.1f}) (n {len(v)})")


if __name__ == "__main__":
    main()
