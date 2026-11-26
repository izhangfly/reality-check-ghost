"""Reality Gap Forecaster.

For each candidate checkpoint: success on clean sim, success under the pre-registered reality prior
(rc.robust.battery.REALITY_PRIOR, every axis on at once), and one-axis-at-a-time sensitivities.
The forecast of real success is the prior-weighted success with an 80 % Wilson interval. The real-final
checkpoint is the one with the best LOWER bound. Results are written to JSON and posted to the portal.

    python -m rc.robust.forecast --weights <dir> [--weights <dir2> ...] --tasks all --seeds 0-9
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from rc.common.paths import runs_dir
from rc.common.types import TASK_IDS, DRConfig
from rc.robust import battery

# evaluate(weights_dir, task_ids, seeds, dr_for_seed) -> list of {"task_id","seed","success",...}
Evaluator = Callable[[str, list[str], list[int], Callable[[int], DRConfig]], list[dict]]


def wilson(k: int, n: int, z: float = 1.2816) -> tuple[float, float, float]:
    """Mean and two-sided Wilson interval (z=1.2816 -> 80 %)."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def _rate(results: list[dict]) -> tuple[float, float, float, int]:
    k = sum(1 for r in results if r.get("success"))
    n = len(results)
    m, lo, hi = wilson(k, n)
    return m, lo, hi, n


def forecast_checkpoint(evaluate: Evaluator, weights: str, tasks: list[str], seeds: list[int],
                        axes: list[str] | None = None, axis_seeds: list[int] | None = None) -> dict:
    t0 = time.time()
    clean = evaluate(weights, tasks, seeds, lambda s: battery.clean(s))
    real = evaluate(weights, tasks, seeds, lambda s: battery.reality_sample(s))
    out = {"weights": weights, "tasks": tasks, "seeds": seeds, "prior": battery.REALITY_PRIOR}
    cm, clo, chi, cn = _rate(clean)
    rm, rlo, rhi, rn = _rate(real)
    out["clean"] = {"mean": cm, "lo80": clo, "hi80": chi, "n": cn}
    out["forecast_real"] = {"mean": rm, "lo80": rlo, "hi80": rhi, "n": rn}
    out["gap"] = round(cm - rm, 4)
    per_task = {}
    for t in tasks:
        c = [r for r in clean if r["task_id"] == t]
        r_ = [r for r in real if r["task_id"] == t]
        per_task[t] = {"clean": _rate(c)[0], "real": _rate(r_)[0]}
    out["per_task"] = per_task
    sens = {}
    for ax in (axes if axes is not None else list(battery.AXES)):
        res = evaluate(weights, tasks, axis_seeds or seeds[: max(2, len(seeds) // 2)],
                       lambda s, ax=ax: battery.one_axis(ax, 1.0, s))
        m, lo, hi, n = _rate(res)
        sens[ax] = {"mean": m, "drop_vs_clean": round(cm - m, 4), "n": n}
    out["sensitivity"] = dict(sorted(sens.items(), key=lambda kv: -kv[1]["drop_vs_clean"]))
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def choose(forecasts: list[dict]) -> dict:
    """Best lower bound on forecast real success; ties broken by clean success."""
    return max(forecasts, key=lambda f: (f["forecast_real"]["lo80"], f["clean"]["mean"]))


def post(forecast: dict, register: bool = False) -> None:
    try:
        from rc.portal_client.client import PortalClient
        c = PortalClient.from_env()
        fr = forecast["forecast_real"]
        c.create_forecast(checkpoint=forecast["weights"], predicted_mean=fr["mean"], lo80=fr["lo80"],
                          hi80=fr["hi80"], per_axis=forecast.get("sensitivity", {}), registered=register,
                          extra={"clean": forecast["clean"], "gap": forecast["gap"], "prior": forecast["prior"]})
    except Exception as exc:
        print(f"[forecast] portal post skipped: {exc}")


def _parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x]


def default_evaluator() -> Evaluator:
    """In-process evaluation on MockCell (or rc_engine once wrapped) through the practice runner."""
    from rc.runner.practice import evaluate_weights  # provided by the runner workstream
    return evaluate_weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", action="append", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--axes", default="all")
    ap.add_argument("--register", action="store_true", help="mark as the pre-registered forecast for the final")
    ap.add_argument("--no-portal", action="store_true")
    ap.add_argument("--perception", default="policy", choices=["policy", "ghost", "ghost_noisy"],
                    help="policy: the package's own segmenter; ghost / ghost_noisy: sim-truth painting (noisy = "
                         "with SAM 3-calibrated mask errors), for laptops where SAM 3 is too slow")
    ap.add_argument("--axis-seeds", default="", help="seeds for the one-axis sweeps (default: half of --seeds)")
    a = ap.parse_args()
    tasks = list(TASK_IDS) if a.tasks == "all" else a.tasks.split(",")
    axes = None if a.axes == "all" else a.axes.split(",")
    ev = default_evaluator()
    if a.perception != "policy":
        base_ev, mode = ev, a.perception
        ev = lambda w, t, s, d: base_ev(w, t, s, d, gt_grounding=mode)   # noqa: E731
    axis_seeds = _parse_seeds(a.axis_seeds) if a.axis_seeds else None
    fcs = [forecast_checkpoint(ev, w, tasks, _parse_seeds(a.seeds), axes, axis_seeds) for w in a.weights]
    for f in fcs:
        f["perception"] = a.perception
    best = choose(fcs)
    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "candidates": fcs, "chosen": best["weights"]}
    out = runs_dir("forecasts") / f"forecast_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"chosen": best["weights"], "forecast_real": best["forecast_real"], "clean": best["clean"],
                      "file": str(out)}, indent=2))
    if not a.no_portal:
        for f in fcs:
            post(f, register=a.register and f is best)


if __name__ == "__main__":
    main()
