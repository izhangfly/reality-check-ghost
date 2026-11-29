"""Flatten the precision/speed sweep rows into one record per release of a held part (for the controller work).

    python tools/ps_export_releases.py --rows cam_A.jsonl,cam_B.jsonl,truth_A.jsonl,truth_B.jsonl --out releases.jsonl.gz

Per record: episode keys (task, seed, profile, arm), the engine goal the part belongs to (seat, seat_kind, on), the
measures (err, tol, q) at the release / after the pads opened / at the episode end, the error components (xy mm), and the
trajectory window around the release: `traj` is a list of steps, step = [step, q_cmd(6), q_live(6), p_cmd(3 mm),
p_live(3 mm), gripper_cmd, gripper_obs, true_part_xyz(3 mm) | null]; `traj` runs from PRE steps before the release
(commanded target and live joints at the START of the step, after the teacher committed its command for that step, see
tools/ps_trace.py) to POST steps after. q_cmd is the command the teacher tracks (HOME_Q + every applied delta), q_live the
measured joints before the step; p_* are the flange (gripperframe site) positions, observation frame (world minus
base_link), mm. Final episode Q = min of the engine measure quality over the last 6 steps (hold).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with gzip.open(a.out, "wt") as fh:
        for path in a.rows.split(","):
            for ln in Path(path).read_text().splitlines():
                r = json.loads(ln)
                ps = r.get("ps") or {}
                q = ps.get("qmin") or []
                for i, rel in enumerate(ps.get("releases") or []):
                    traj = [[h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]] for h in rel.get("hist", [])] + \
                           [[p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]] for p in rel.get("post", [])]
                    # the pre-window entries are the state at the start of the step and carry a phase string at [8]
                    rec = {"task": r["task"], "seed": r["seed"], "profile": r.get("profile"), "arm": r.get("arm"),
                           "success": r.get("success"), "steps": r.get("steps"), "quality": r.get("quality"),
                           "release_index": i, "n_releases": len(ps["releases"]),
                           **{k: rel.get(k) for k in ("t_r", "opened_step", "part", "true_part", "kit", "prev_phase", "goal",
                                                      "seat_true_xy_mm", "seat_est_xy_mm", "seat_err_xy_mm", "at_release",
                                                      "lag_q_rad", "lag_flange_mm", "site_live_mm", "site_cmd_mm",
                                                      "site_rot_err_deg", "belief_at_cmd_world_mm", "grasp", "measures_t_r",
                                                      "after_open", "after_post", "final", "moved_since_t_r_mm")},
                           "qmin_window": q[max(0, rel["t_r"] - 4): rel["t_r"] + 46], "qmin_window_start": max(0, rel["t_r"] - 4),
                           "traj": traj}
                    fh.write(json.dumps(rec) + "\n")
                    n += 1
    print(n, "releases ->", a.out)


if __name__ == "__main__":
    main()
