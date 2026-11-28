"""Truth-state washer-on-standing-bolt parameter sweep: job plan + summary.

    python tools/sweep_washer_onbolt_plan.py plan --stage 1 --seeds 9810101-9810103 --out /tmp/wob_plan1.json
    RC_MODAL_GPU=none RC_ENGINE=... RC_WEIGHTS_DIR=... modal run tools/modal_eval_packed.py --state truth \
        --pack configs/sweep_washer_onbolt --plan /tmp/wob_plan1.json --out /tmp/wob_stage1.json
    python tools/sweep_washer_onbolt_plan.py table /tmp/wob_stage1.json

The pack (configs/sweep_washer_onbolt) is 9 layouts (the washer-on-bolt stand-in forms of sweep batches b1-b7c:
spawn xy / jitter / yaw of bolt and washer, as in s5_26 / s5_27 / s5_28) x 4 (washer, bolt) pairs the engine accepts
(M16-M16, M20-M16, M33-M24, M33-M30; an M12 washer fits no bolt). Arms are TeacherConfig override strings.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "configs" / "sweep_washer_onbolt"

# stage 1: one factor at a time around the build-sub10 + soft_close_depth=0.002 base
STAGE1 = {
    "base": "",
    "sc0.001": "soft_close_depth=0.001",
    "sc0.003": "soft_close_depth=0.003",
    "sc0.008(sub10)": "soft_close_depth=0.008",
    "cup0": "onbolt_c_up=0.0",
    "cup0.001": "onbolt_c_up=0.001",
    "cup0.004": "onbolt_c_up=0.004",
    "cup0.008": "onbolt_c_up=0.008",
    "rm0.004": "onbolt_release_margin=0.004",
    "rm0.007": "onbolt_release_margin=0.007",
    "rm0.02": "onbolt_release_margin=0.02",
    "staged": "staged_release=1",
    "up0.02": "onbolt_release_up=0.02",
    "up0.08": "onbolt_release_up=0.08",
    "ring_wide": "onbolt_ring_r1=0.002,onbolt_ring_r2=0.004,onbolt_ring_r3=0.006,onbolt_ring_n=8",
    "ring_fine": "onbolt_ring_r1=0.001,onbolt_ring_r2=0.002,onbolt_ring_n=8",
    "desc0.03": "onbolt_desc_v=0.03",
    "wait5": "release_wait=5",
    "pre0.008": "onbolt_pre_up=0.008",
}


def arms_for(stage: str) -> dict:
    if stage == "1":
        return STAGE1
    path = Path(stage)           # stage 2: a JSON {arm: cfg}
    return json.loads(path.read_text())


def make_plan(stage: str, seeds: list[int]) -> list:
    tasks = sorted(p.stem for p in PACK.glob("*.json"))
    return [[t, s, False, cfg, "public", arm] for arm, cfg in arms_for(stage).items() for t in tasks for s in seeds]


def table(paths: list[str]) -> None:
    rows = []
    for p in paths:
        rows += json.loads(Path(p).read_text())["episodes"]
    pair = lambda r: r["task"].split("_", 2)[2]          # noqa: E731  m16_m16 ...
    arms = list(dict.fromkeys(r.get("arm", "") for r in rows))
    pairs = sorted({pair(r) for r in rows})
    print(f"{'arm':16s} {'n':>4s} {'ok%':>5s} {'Q':>5s} {'Qall':>5s} {'pts':>5s} {'steps':>6s} | " +
          " | ".join(f"{q:^19s}" for q in pairs))
    print(f"{'':16s} {'':>4s} {'':>5s} {'':>5s} {'':>5s} {'':>5s} {'':>6s} | " + " | ".join(f"{'ok  Q   steps':^19s}" for _ in pairs))

    def cell(rs):
        ok = [r for r in rs if r["success"]]
        q = sum(r.get("quality") or 0 for r in ok) / max(1, len(ok))
        st = sum(r["steps"] for r in ok) / max(1, len(ok))
        return f"{len(ok):3d}/{len(rs):<3d} {q:.2f} {st:4.0f}"
    for a in arms:
        rs = [r for r in rows if r.get("arm", "") == a]
        ok = [r for r in rs if r["success"]]
        q = sum(r.get("quality") or 0 for r in ok) / max(1, len(ok))
        qall = sum((r.get("quality") or 0) if r["success"] else 0 for r in rs) / len(rs)
        pts = sum(r["points"] for r in rs) / len(rs)
        st = sum(r["steps"] for r in ok) / max(1, len(ok))
        print(f"{a:16s} {len(rs):4d} {100 * len(ok) / len(rs):5.1f} {q:5.3f} {qall:5.3f} {pts:5.1f} {st:6.0f} | " +
              " | ".join(f"{cell([r for r in rs if pair(r) == q_]):19s}" for q_ in pairs))
    lims = collections.Counter(r.get("quality_limit") for r in rows if r["success"])
    print("quality limiter (successes, all arms):", dict(lims))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--stage", default="1")
    p.add_argument("--seeds", default="9810101-9810103")
    p.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "plan":
        sys.path.insert(0, str(ROOT / "tools"))
        from eval_fastener import parse_seeds
        plan = make_plan(a.stage, parse_seeds(a.seeds))
        Path(a.out).write_text(json.dumps(plan))
        print(len(plan), "jobs,", len(arms_for(a.stage)), "arms")
    else:
        table(a.paths)


if __name__ == "__main__":
    main()
