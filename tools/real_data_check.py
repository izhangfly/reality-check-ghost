"""Real UR12e data vs the teacher's sim assumptions (dev tool, not judge-safe: needs pyarrow + pandas).

Reads only the LeRobot v3 parquet + metadata of w3joe/reality-check-dataset (revision v3.0, no videos):

    D=$RC_STORE/hf/reality-check-dataset-v3meta      # data/chunk-000/*.parquet, meta/, annotations/, conversion_provenance.json
    python tools/real_data_check.py --data $D [--json out.json]

Reports per task and source (human demo / policy rollout): episode length, gripper close/open timing (command edge ->
first movement -> settled), the settled opening while holding (per task), joint speeds and per-step deltas, TCP
speed from forward kinematics (ghost.arm.NumpyArm, the judge-time chain), and the approach before each close
(height above the table, final descent speed, dwell, tool tilt). Findings: notes/REAL_DATA_CHECK.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))

DT = 0.05
TABLE_Z = -0.187          # table top in the robot base frame (engine f864e36, ghost.arm calib)


def load(data: Path):
    import pandas as pd
    import pyarrow.parquet as pq
    df = pd.concat([pq.read_table(p).to_pandas() for p in sorted((data / "data").rglob("*.parquet"))])
    prov = {d["episode_index"]: d for d in json.loads((data / "conversion_provenance.json").read_text())}
    notes = {}
    with open(data / "annotations" / "task_classifications.csv") as f:
        for r in csv.DictReader(f):
            notes[r["path"]] = r
    return df, prov, notes


def kind_of(prov: dict, notes: dict) -> str:
    n = notes.get(prov["source_path"], {})
    txt = (n.get("notes", "") + " " + n.get("observed_action", "")).lower()
    if "policy" in txt or "rollout" in txt or prov.get("source_kind") == "mcap":
        return "policy"
    return "human"


def edges(cmd: np.ndarray, closing: bool) -> list[int]:
    b = cmd < 0.5
    if not closing:
        b = ~b
    return [i for i in range(1, len(b)) if b[i] and not b[i - 1]]


def settle_index(x: np.ndarray, i0: int, tol: float = 0.002, n: int = 3) -> int | None:
    for i in range(i0 + 1, len(x) - n):
        if np.all(np.abs(np.diff(x[i:i + n + 1])) < tol):
            return i
    return None


def analyse(data: Path) -> dict:
    from ghost.arm import NumpyArm
    arm = NumpyArm()
    df, prov, notes = load(data)
    out: dict = {"episodes": {}, "closes": [], "opens": [], "approach": []}
    speeds = defaultdict(list)
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        st = np.stack(g["observation.state"].to_numpy())
        vel = np.stack(g["observation.velocity"].to_numpy())
        act = np.stack(g["action"].to_numpy())
        pv = prov[int(ep)]
        task, kind = pv["task_id"], kind_of(pv, notes)
        key = f"{task}/{kind}"
        q, grip, cmd = st[:, :6], st[:, 6], act[:, 6]
        tcp = np.array([arm.fk(qq)[0] for qq in q])
        rz = np.array([arm.fk(qq)[1][:, 2] for qq in q])
        v_tcp = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / DT
        dq = np.abs(np.diff(q, axis=0))
        out["episodes"][int(ep)] = {"task": task, "kind": kind, "frames": len(g), "start_q": q[0].round(3).tolist(),
                                    "cmd_values": sorted({round(float(c), 2) for c in cmd})[:8]}
        speeds[key].append({"v_tcp_p95": float(np.percentile(v_tcp, 95)), "v_tcp_max": float(v_tcp.max()),
                            "dq_max": dq.max(0).tolist(), "dq_p99": np.percentile(dq, 99, axis=0).tolist(),
                            "qd_max": np.abs(vel).max(0).tolist(),
                            "vel_vs_diff": float(np.median(np.abs(vel[1:] - np.diff(q, axis=0) / DT)))})
        for i in edges(cmd, closing=True):
            j0 = next((k for k in range(i, min(i + 40, len(grip) - 1)) if grip[k] < grip[i - 1] - 0.01), None)
            js = settle_index(grip, i if j0 is None else j0)
            fin = float(np.median(grip[js:js + 5])) if js is not None else float("nan")
            # approach: the 2 s before the close edge
            a = max(0, i - 40)
            seg = tcp[a:i + 1]
            vz = np.diff(seg[:, 2]) / DT
            vv = np.linalg.norm(np.diff(seg, axis=0), axis=1) / DT
            dwell = 0
            for k in range(len(vv) - 1, -1, -1):
                if vv[k] < 0.01:
                    dwell += 1
                else:
                    break
            tilt = float(np.degrees(np.arccos(np.clip(-rz[i, 2], -1, 1))))   # tool z vs straight down
            out["closes"].append({"key": key, "ep": int(ep), "step": i, "open_before": float(grip[i - 1]),
                                  "start_lag": None if j0 is None else j0 - i, "settle_steps": None if js is None else js - i,
                                  "final": fin, "z_above_table": float(tcp[i, 2] - TABLE_Z),
                                  "descent_v_last10": float(-np.mean(vz[-10:])) if len(vz) >= 10 else float("nan"),
                                  "dwell_steps": dwell, "tilt_deg": tilt})
        for i in edges(cmd, closing=False):
            js = settle_index(grip, i)
            out["opens"].append({"key": key, "ep": int(ep), "settle_steps": None if js is None else js - i,
                                 "from": float(grip[i - 1]), "to": float(np.median(grip[js:js + 5])) if js else None})
    out["speeds"] = speeds
    return out


def summarise(r: dict) -> dict:
    s: dict = {}
    eps = r["episodes"].values()
    for key in sorted({f"{e['task']}/{e['kind']}" for e in eps}):
        fr = [e["frames"] for e in eps if f"{e['task']}/{e['kind']}" == key]
        cl = [c for c in r["closes"] if c["key"] == key]
        op = [o for o in r["opens"] if o["key"] == key]
        sp = r["speeds"][key]
        med = lambda xs: None if not xs else round(float(np.median(xs)), 3)  # noqa: E731
        pct = lambda xs, p: None if not xs else round(float(np.percentile(xs, p)), 3)  # noqa: E731
        good = [c for c in cl if c["settle_steps"] is not None and c["final"] == c["final"]]
        s[key] = {
            "episodes": len(fr), "frames_median": med(fr), "frames_p90": pct(fr, 90),
            "closes": len(cl), "closes_per_episode": round(len(cl) / max(1, len(fr)), 2),
            "close_start_lag_steps_median": med([c["start_lag"] for c in cl if c["start_lag"] is not None]),
            "close_settle_steps_median": med([c["settle_steps"] for c in good]),
            "close_settle_steps_p90": pct([c["settle_steps"] for c in good], 90),
            "final_opening_while_closed": sorted(round(c["final"], 3) for c in good),
            "open_settle_steps_median": med([o["settle_steps"] for o in op if o["settle_steps"] is not None]),
            "tcp_speed_p95_median_mps": med([x["v_tcp_p95"] for x in sp]),
            "tcp_speed_max_mps": pct([x["v_tcp_max"] for x in sp], 100),
            "joint_step_max_rad": np.max([x["dq_max"] for x in sp], axis=0).round(3).tolist(),
            "joint_step_p99_rad": np.median([x["dq_p99"] for x in sp], axis=0).round(3).tolist(),
            "vel_vs_diff_median_rad_s": med([x["vel_vs_diff"] for x in sp]),
            "close_z_above_table_m": [pct([c["z_above_table"] for c in good], p) for p in (10, 50, 90)],
            "close_descent_v_mps_median": med([c["descent_v_last10"] for c in good]),
            "close_dwell_steps_median": med([c["dwell_steps"] for c in good]),
            "close_tilt_deg": [pct([c["tilt_deg"] for c in good], p) for p in (10, 50, 90)],
        }
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    r = analyse(Path(a.data))
    s = summarise(r)
    print(json.dumps(s, indent=1))
    starts = np.array([e["start_q"] for e in r["episodes"].values()])
    print("start q median", np.median(starts, 0).round(3).tolist(), "spread", starts.std(0).round(3).tolist())
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": s, "raw": {k: v for k, v in r.items() if k != "speeds"}},
                                           indent=1, default=str))


if __name__ == "__main__":
    main()
