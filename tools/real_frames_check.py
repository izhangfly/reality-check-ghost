"""Run the submission's perception (det_real_v3 YOLO-pose + the classical/hybrid pipeline) on REAL frames of the
organisers' dataset (w3joe/reality-check-dataset v3.0, LeRobot v3) and on simulator frames of the real_cell room,
and write per-frame counts plus overlay sheets for eyeballing. Dev tool (needs pandas, pyarrow, ultralytics, the
engine); not judge-time code.

    python tools/real_frames_check.py --data DS --engine ENGINE --weights W --out OUT [--episodes 0,5,30,45]

DS needs meta/, data/, conversion_provenance.json and the videos/*/chunk-000/file-00N.mp4 that hold the chosen
episodes. Frames per real episode: step 0 (arm at HOME) in all three cameras, and the wrist camera 12 and 4 steps
before the first gripper close (the approach over the part). Sim: the same frames for seeds of the public tasks in
the real_cell room (step 0, and the wrist above each part at a top-down hover), with simulator truth for recall.
Writes OUT/rows.json, OUT/summary.json and OUT/sheet_*.jpg.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "teacher"
for p in (str(ROOT), str(SUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

CAMS = ("wrist", "left", "right")
COLORS = {"bolt": (255, 80, 80), "nut": (80, 220, 80), "washer": (80, 160, 255), "fixture": (255, 220, 0)}


# ------------------------------------------------------------------------------------------------ real frames
def load_real(ds: Path):
    import pandas as pd
    meta = pd.read_parquet(ds / "meta/episodes/chunk-000/file-000.parquet")
    data = pd.concat([pd.read_parquet(p) for p in sorted((ds / "data").rglob("*.parquet"))])
    prov = {d["episode_index"]: d for d in json.loads((ds / "conversion_provenance.json").read_text())}
    tasks = pd.read_parquet(ds / "meta/tasks.parquet")
    return meta, data, prov, tasks


def read_frame(ds: Path, cam: str, file_index: int, t: float) -> np.ndarray | None:
    import cv2
    path = ds / f"videos/observation.images.{cam}/chunk-000/file-{file_index:03d}.mp4"
    if not path.is_file():
        return None
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 20)))
    ok, bgr = cap.read()
    cap.release()
    return bgr[..., ::-1].copy() if ok else None


def real_samples(ds: Path, episodes: list[int]):
    meta, data, prov, tasks = load_real(ds)
    instr = {int(v): k for k, v in tasks["task_index"].items()} if "task_index" in tasks else {}
    out = []
    for ep in episodes:
        row = meta[meta.episode_index == ep].iloc[0]
        g = data[data.episode_index == ep].sort_values("frame_index")
        st = np.stack(g["observation.state"].to_numpy())
        act = np.stack(g["action"].to_numpy())
        closes = [i for i in range(1, len(act)) if act[i, 6] < 0.5 <= act[i - 1, 6]]
        close = closes[0] if closes else len(act) // 2
        task = prov[int(ep)]["task_id"]
        text = instr.get(int(g["task_index"].iloc[0]), "") if "task_index" in g else ""
        steps = [("home", 0, CAMS), ("approach-12", max(0, close - 12), ("wrist",)),
                 ("approach-4", max(0, close - 4), ("wrist",))]
        for tag, s, cams in steps:
            imgs = {}
            for c in cams:
                fi = int(row[f"videos/observation.images.{c}/file_index"])
                t0 = float(row[f"videos/observation.images.{c}/from_timestamp"])
                im = read_frame(ds, c, fi, t0 + s / 20.0)
                if im is not None:
                    imgs[c] = im
            out.append({"src": "real", "episode": int(ep), "task": task, "tag": tag, "step": int(s),
                        "q": st[s, :6].tolist(), "gripper": float(st[s, 6]), "instruction": text, "images": imgs,
                        "truth": None, "operator": prov[int(ep)].get("source_kind")})
    return out


# ------------------------------------------------------------------------------------------------ engine helpers
class Engine:
    def __init__(self, engine: Path):
        sys.path.insert(0, str(engine))
        os.environ.setdefault("MUJOCO_GL", "egl")
        from rc_engine.tasks.tabletop import TabletopEnv
        self.TabletopEnv = TabletopEnv
        self.envs: dict = {}

    def env(self, task: str):
        if task not in self.envs:
            e = self.TabletopEnv(task)
            e.render = True
            e.configure_episode("three_view", 1200)
            self.envs[task] = e
        return self.envs[task]

    def proprio(self, task: str, q, gripper: float) -> dict:
        """ee_pos / ee_quat for joint vector q, exactly as the engine reports them (base frame)."""
        import mujoco
        from rc_engine import cell
        e = self.env(task)
        if getattr(e, "data", None) is None or e.episode is None:
            e.reset(0, {"profile": "public", "room": "real_cell"})
        d = mujoco.MjData(e.model)
        d.qpos[:] = e.data.qpos
        d.qpos[:6] = np.asarray(q, float)
        mujoco.mj_forward(e.model, d)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[e.tip])
        return {"joint_pos": list(map(float, q)), "joint_vel": [0.0] * 6, "gripper": float(gripper),
                "ee_pos": (d.site_xpos[e.tip] - [0.0, 0.0, cell.BASE_Z]).tolist(), "ee_quat": quat.tolist()}


def sim_samples(eng: Engine, tasks: list[str], seeds: list[int]):
    import mujoco
    from ghost.arm import NumpyArm
    arm = NumpyArm()
    out = []
    for task in tasks:
        for seed in seeds:
            e = eng.env(task)
            raw = e.reset(int(seed), {"profile": "public", "room": "real_cell"})
            truth = []
            for n, tp in e._parts.items():
                pos, _ = e.part_pose(n)
                truth.append({"name": n, "kit": tp.part.part_id, "pos": [float(v) for v in pos]})
            text = getattr(e.episode, "instruction", "") or ""
            q0 = np.asarray(raw.joint_pos, float)
            out.append({"src": "sim", "episode": int(seed), "task": task, "tag": "home", "step": 0, "q": q0.tolist(),
                        "gripper": float(raw.gripper), "instruction": text,
                        "images": {k: np.asarray(v) for k, v in raw.images.items()}, "truth": truth})
            # wrist hover over each part: palm 0.15 m above it, pointing down (as in the real approach frames)
            for t in truth:
                p = np.asarray(t["pos"], float) - [0.0, 0.0, _base_z()]
                tgt = p + [0.0, 0.0, 0.15]
                R = arm.fk(q0)[1]          # keep the HOME tool orientation (pointing down)
                try:
                    q, ok = arm.solve(q0, tgt, R)
                except Exception:  # noqa: BLE001
                    q, ok = None, False
                if not ok:
                    continue
                d = e.data
                saved = d.qpos.copy()
                d.qpos[:6] = q
                mujoco.mj_forward(e.model, d)
                im = e._grab(d, "wrist", (640, 360))
                d.qpos[:] = saved
                mujoco.mj_forward(e.model, d)
                out.append({"src": "sim", "episode": int(seed), "task": task, "tag": f"hover-{t['kit']}", "step": 0,
                            "q": [float(v) for v in q], "gripper": 1.0, "instruction": text,
                            "images": {"wrist": np.asarray(im)}, "truth": truth, "hover_kit": t["kit"]})
    return out


def _base_z() -> float:
    from rc_engine import cell
    return float(cell.BASE_Z)


# ------------------------------------------------------------------------------------------------ perception
def run_perception(samples, eng: Engine):
    from ghost.perception.vlm_local.classical import detector as D
    from ghost.perception.vlm_local.classical import vision as V
    det = D.get_detector()
    assert det is not None, "detector did not load (RC_WEIGHTS_DIR / ultralytics)"
    rows = []
    for s in samples:
        dets = det.predict_views(s["images"])
        r = {k: s[k] for k in ("src", "episode", "task", "tag", "step", "q", "gripper", "instruction", "operator")
             if k in s}
        r["truth"] = s["truth"]
        r["hover_kit"] = s.get("hover_kit")
        r["dets"] = {v: [{"cls": d.class_name, "kind": d.kind, "conf": round(d.conf, 3),
                          "xyxy": [round(x, 1) for x in d.xyxy],
                          "kp": [[round(float(a), 1), round(float(b), 1), round(float(c), 2)]
                                 for (a, b), c in zip(d.kpts_xy, d.kpts_conf)]} for d in ds]
                     for v, ds in dets.items()}
        if s["tag"] == "home" and all(c in s["images"] for c in CAMS):
            obs = {"images": s["images"], "proprio": eng.proprio(s["task"] if s["src"] == "sim" else
                                                                 "bolt_to_tray", s["q"], s["gripper"]),
                   "instruction": s["instruction"], "step": 0}
            try:
                cl = V._estimate_scene_classical(obs)
                hy = V.estimate_scene(obs)
                r["classical"] = _scene_summary(cl)
                r["hybrid"] = _scene_summary(hy)
            except Exception as exc:  # noqa: BLE001
                r["scene_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(r)
        s["_row"] = r
    return rows


def _scene_summary(sc: dict) -> dict:
    return {"source": sc.get("perception_source"), "fixture_position": [round(float(v), 4) for v in
                                                                         (sc.get("fixture_position") or [])],
            "fixture_yaw_deg": round(math.degrees(float(sc.get("fixture_yaw", 0.0))), 2),
            "fixture_confidence": round(float(sc.get("fixture_confidence", 0.0)), 3),
            "parts": [{"kind": p.get("kind"), "pos": [round(float(v), 4) for v in p.get("position", [])],
                       "conf": round(float(p.get("confidence", 0.0)), 3), "pose": p.get("pose"),
                       "views": p.get("views")} for p in (sc.get("parts") or [])],
            "calib": {k: (v if isinstance(v, (int, float, str)) else None)
                      for k, v in (sc.get("camera_calibration") or {}).items()} if isinstance(
                sc.get("camera_calibration"), dict) else None}


# ------------------------------------------------------------------------------------------------ overlays
def overlay(img: np.ndarray, dets: list[dict], label: str) -> np.ndarray:
    import cv2
    im = np.ascontiguousarray(img[..., ::-1]).copy()
    for d in dets:
        c = COLORS.get(d["kind"], (200, 200, 200))[::-1]
        x0, y0, x1, y1 = map(int, d["xyxy"])
        cv2.rectangle(im, (x0, y0), (x1, y1), c, 2)
        cv2.putText(im, f"{d['cls'].replace('_', ' ')} {d['conf']:.2f}", (x0, max(10, y0 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
        for (u, v, k) in d["kp"]:
            if k > 0.5:
                cv2.circle(im, (int(u), int(v)), 3, c, -1)
    cv2.putText(im, label, (6, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def sheets(samples, out: Path, per_sheet: int = 12):
    import cv2
    tiles = []
    for s in samples:
        r = s["_row"]
        for c in CAMS:
            if c in s["images"]:
                lab = f"{s['src']} {s['task'][:14]} ep{s['episode']} {s['tag']} {c}"
                tiles.append((s["src"], cv2.resize(overlay(s["images"][c], r["dets"].get(c, []), lab), (480, 270))))
    for src in ("real", "sim"):
        ts = [t for k, t in tiles if k == src]
        for i in range(0, len(ts), per_sheet):
            chunk = ts[i:i + per_sheet]
            while len(chunk) % 3:
                chunk.append(np.zeros_like(chunk[0]))
            rows = [np.hstack(chunk[j:j + 3]) for j in range(0, len(chunk), 3)]
            cv2.imwrite(str(out / f"sheet_{src}_{i // per_sheet:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


# ------------------------------------------------------------------------------------------------ summary
def summarise(rows) -> dict:
    out: dict = {}
    for r in rows:
        key = f"{r['src']}/{r['task']}/{r['tag'].split('-')[0]}"
        o = out.setdefault(key, {"frames": 0, "per_view": {}})
        o["frames"] += 1
        for v, ds in r["dets"].items():
            pv = o["per_view"].setdefault(v, {"frames": 0, "with_part": 0, "with_nut": 0, "with_bolt": 0,
                                              "with_washer": 0, "with_fixture": 0, "parts_total": 0,
                                              "conf_sum": 0.0, "classes": {}})
            pv["frames"] += 1
            parts = [d for d in ds if d["kind"] != "fixture"]
            pv["with_part"] += bool(parts)
            for k in ("nut", "bolt", "washer", "fixture"):
                pv[f"with_{k}"] += any(d["kind"] == k for d in ds)
            pv["parts_total"] += len(parts)
            pv["conf_sum"] += sum(d["conf"] for d in parts)
            for d in ds:
                pv["classes"][d["cls"]] = pv["classes"].get(d["cls"], 0) + 1
        if r["src"] == "sim" and r.get("truth") and r["tag"] == "home":
            # recall at home: a truth part is found if some view has a detection of its kit
            o.setdefault("truth_parts", 0)
            o.setdefault("found_any_view", 0)
            o.setdefault("found_right_size", 0)
            seen = {d["cls"] for ds in r["dets"].values() for d in ds}
            kinds = {d["kind"] for ds in r["dets"].values() for d in ds}
            for t in r["truth"]:
                o["truth_parts"] += 1
                o["found_right_size"] += t["kit"] in seen
                o["found_any_view"] += t["kit"].split("_")[0] in kinds
        if r["tag"].startswith("hover") and r.get("hover_kit"):
            o.setdefault("hover_found_kind", 0)
            o.setdefault("hover_found_size", 0)
            ds = r["dets"].get("wrist", [])
            o["hover_found_kind"] += any(d["kind"] == r["hover_kit"].split("_")[0] for d in ds)
            o["hover_found_size"] += any(d["cls"] == r["hover_kit"] for d in ds)
    for o in out.values():
        for pv in o["per_view"].values():
            pv["mean_conf"] = round(pv.pop("conf_sum") / max(1, pv["parts_total"]), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default="0,5,10,15,20,30,34,38,42,45,47,50,55")
    ap.add_argument("--sim-seeds", default="2200-2205")
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.engine))
    samples = real_samples(Path(a.data), [int(x) for x in a.episodes.split(",")])
    if not a.no_sim:
        lo, _, hi = a.sim_seeds.partition("-")
        samples += sim_samples(eng, ["bolt_to_tray", "bolt_and_nut_to_fixture"], list(range(int(lo), int(hi or lo) + 1)))
    rows = run_perception(samples, eng)
    (out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
    summ = summarise(rows)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    sheets(samples, out)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
