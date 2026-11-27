"""Why does the scripted (geom) policy fail cup_place with SAM 3 but not with simulator masks?

Runs place episodes in-process and, after every request, compares the policy's own target and destination
estimates (the median it plans with) with the simulator's true object positions. Prints one line per episode:
estimate errors, the waypoint it ended on, and which plate the destination estimate is nearest to.

    python tools/diag_geom_place.py --weights $RC_STORE/runs/weights/geom_mc4_sam3 --seeds 50-54
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


class Probe:
    """Wraps an InProcessClient: after each reply, snapshots the geom state and the sim truth."""

    def __init__(self, client, policy, env):
        self.c, self.policy, self.env = client, policy, env
        self.rows: list[dict] = []

    def __getattr__(self, k):
        return getattr(self.c, k)

    def post(self, body: bytes):
        out = self.c.post(body)
        req = json.loads(body)
        eps = self.policy._episodes                      # keyed internally; the one just served is last
        ep = next(reversed(eps.values())) if eps else None
        st = (ep.scratch.get("geom") if ep else None) or {}
        pv = self.env.privileged(masks=False)
        spec = pv.spec
        obj = {n: np.asarray(o.pos, float).tolist() for n, o in pv.objects.items()}
        tgt = np.median(np.asarray(st["tgt"]), axis=0).tolist() if st.get("tgt") else None
        dst = None
        if st.get("dst"):
            top = np.argsort(st.get("dst_area", [0] * len(st["dst"])))[-3:]
            dst = np.median(np.asarray(st["dst"])[top], axis=0).tolist()
        wp = st["wps"][st["i"]][0] if st.get("wps") and st.get("i", 0) < len(st["wps"]) else None
        g = ep.scratch.get("_last_grounding") if ep else None
        self.rows.append({"step": req["step"], "tgt_est": tgt, "dst_est": dst, "wp": wp, "locked": st.get("locked"),
                          "target": spec.target, "destination": spec.destination, "objects": obj,
                          "g_target": getattr(g, "target_name", None), "g_dest": getattr(g, "destination_name", None),
                          "dst_px": {c: int(np.sum(m)) for c, m in (g.destination.items() if g else [])}})
        return out


def _xy(a, b):
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2]))) if a is not None and b is not None else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--task", default="cup_place_v0")
    ap.add_argument("--seeds", default="50-54")
    ap.add_argument("--out", default=None, help="write every row as JSON lines here")
    a = ap.parse_args()

    from rc.runner.practice import InProcessClient, load_policy, make_env, parse_seeds, run_episode
    env = make_env("rc.sim.mockcell:MockCell")
    policy = load_policy(a.weights)
    rows_all = []
    for seed in parse_seeds(a.seeds):
        probe = Probe(InProcessClient(policy, "diag"), policy, env)
        res = run_episode(env, probe, a.task, seed, budget_s=1500)
        r = probe.rows
        last = r[-1]
        obj = last["objects"]
        tgt_err = [_xy(x["tgt_est"], x["objects"][x["target"]]) for x in r if x["tgt_est"]]
        dst_true = obj.get(last["destination"]) if last["destination"] else None
        dst_err = _xy(last["dst_est"], dst_true)
        plates = {n: _xy(last["dst_est"], p) for n, p in obj.items() if "plate" in n or "bin" in n}
        nearest = min(plates, key=lambda n: plates[n]) if plates and last["dst_est"] else None
        print(json.dumps({
            "seed": seed, "success": bool(res["success"]), "steps": res["steps"], "last_wp": last["wp"],
            "grounded_as": [last["g_target"], last["g_dest"]], "true": [last["target"], last["destination"]],
            "tgt_err_first_m": round(tgt_err[0], 3) if tgt_err else None,
            "dst_err_m": round(dst_err, 3) if dst_err is not None else None,
            "dst_nearest": nearest, "dst_px_last": last["dst_px"],
        }))
        rows_all += [dict(x, seed=seed) for x in r]
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(x) for x in rows_all))


if __name__ == "__main__":
    main()
