"""GHOST perception bench: SAM 3 (or color) vs GT on sim samples (or synthetic scenes).

    python -m rc.perception.bench                       # auto: sim samples if READY, else synthetic
    python -m rc.perception.bench --scenes synthetic --tasks cup_place_v0 cup_stack_v0 --seeds 0 1 2
    python -m rc.perception.bench --backend color --no-calib

Reports per-camera IoU (target, destination), target-identity accuracy for the text route, the goal
route and the consensus, latency (step-0 full grounding, re-ground, propagated steps), writes painted
examples (raw | painted backend | painted GT) to $RC_STORE/cache/ghost_examples/, the bench table to
$RC_STORE/cache/ghost_bench.{json,md}, and SAM 3 mask-error statistics + recommended augmentation to
$RC_STORE/cache/ghost_noise_calibration.json.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import cv2
import numpy as np

from rc.common.paths import cache_dir

from .api import GhostPerception, default_cfg, paint
from .masks import boundary_distance, centroid, iou
from .samples import list_samples, load_sample, samples_ready
from .synthetic import TASKS, make_scene

CAMS3 = ("overhead", "left", "right")


def _perimeter(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in cnts))


def mask_error(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Error of one predicted mask against GT (used for noise calibration).
    empty = nothing predicted (a drop); wrong = predicted but IoU < 0.5 (wrong object / gross error)."""
    if gt is None or not gt.any():
        return {}
    w = gt.shape[1]
    if pred is None or not pred.any():
        return {"empty": True, "wrong": False, "miss": True, "iou": 0.0, "w": w}
    j = iou(pred, gt)
    if j < 0.5:
        return {"empty": False, "wrong": True, "miss": True, "iou": j, "w": w}
    bmean, b95 = boundary_distance(pred, gt)
    per = max(_perimeter(gt), 1.0)
    signed = (float(pred.sum()) - float(gt.sum())) / per      # + = SAM 3 dilated vs GT, - = eroded
    cshift = float(np.linalg.norm(centroid(pred) - centroid(gt)))
    return {"empty": False, "wrong": False, "miss": False, "iou": j, "bd_mean": bmean, "bd_p95": b95,
            "signed_px": signed, "centroid_px": cshift, "w": w}


def _scenes(args):
    if args.scenes == "samples" or (args.scenes == "auto" and samples_ready()):
        out = [load_sample(d) for d in list_samples()]
        return "samples", [s for s in out if s.spec.target][: args.max_scenes]
    tasks = args.tasks or list(TASKS)
    scenes = []
    for t in tasks:
        for sd in args.seeds:
            scenes.append(make_scene(t, sd, episode=(args.episode_steps > 0 and t == tasks[0] and sd == args.seeds[0]),
                                     cams=CAMS3))
    return "synthetic", scenes


def _ex_image(scene, f, g_be, g_gt, cfg, label):
    pb = paint(f.images, g_be, cfg)
    pg = paint(f.images, g_gt, cfg)
    rows = []
    for c in CAMS3:
        if c not in f.images:
            continue
        row = np.concatenate([f.images[c], pb[c], pg[c]], 1)
        rows.append(row)
    im = np.concatenate(rows, 0)
    im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    bar = np.full((28, im.shape[1], 3), 255, np.uint8)
    w3 = im.shape[1] // 3
    for k, txt in enumerate(("raw", f"painted ({label})", "painted (GT)")):
        cv2.putText(bar, txt, (k * w3 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    bar2 = np.full((26, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar2, f"{scene.task_id} seed {scene.seed}: \"{scene.instruction}\"  ->  {g_be.source} "
                      f"conf {g_be.confidence:.2f}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar2, bar, im], 0)


def run(args) -> dict:
    src, scenes = _scenes(args)
    cfg = default_cfg()
    cfg["backend"] = args.backend
    pb = GhostPerception(cfg)
    gcfg = default_cfg()
    gcfg["backend"] = "gt"
    pg = GhostPerception(gcfg)
    ex_dir = cache_dir("ghost_examples")
    rows, errs = [], []
    lat_full, lat_reground, lat_prop = [], [], []
    t_load = time.perf_counter()
    _ = pb.backend
    load_s = time.perf_counter() - t_load
    for si, s in enumerate(scenes):
        f = s.first
        goal = s.goal_images.get("overhead")
        pb.reset(f"bench-{si}")
        t0 = time.perf_counter()
        g = pb.ground(f.images, s.instruction, goal, f.proprio, 0, privileged=f.privileged)
        lat_full.append(time.perf_counter() - t0)
        info = dict(pb.last_full_info)
        pg.reset(f"bench-gt-{si}")
        g_gt = pg.ground(f.images, s.instruction, goal, f.proprio, 0, privileged=f.privileged)
        M = f.privileged.masks
        tgt, dst = s.spec.target, s.spec.destination
        r = {"scene": f"{s.task_id}_{s.seed}", "instruction": s.instruction, "source": g.source,
             "confidence": g.confidence}
        vis = lambda c, n: c in M and n in M[c] and M[c][n].sum() >= args.min_gt_px   # noqa: E731
        for c in CAMS3:
            if vis(c, tgt):
                r[f"iou_t_{c}"] = iou(g.target.get(c), M[c][tgt])
                errs.append(("target", c, mask_error(g.target.get(c), M[c][tgt])))
            if dst and vis(c, dst):
                r[f"iou_d_{c}"] = iou(g.destination.get(c), M[c][dst])
                errs.append(("destination", c, mask_error(g.destination.get(c), M[c][dst])))
            if c in M and "robot" in M[c] and M[c]["robot"].sum() > 200:
                r[f"iou_r_{c}"] = iou(g.robot.get(c), M[c]["robot"])
                errs.append(("robot", c, mask_error(g.robot.get(c), M[c]["robot"])))
        r["ov_visible"] = bool(vis("overhead", tgt))
        r["side_hits"] = sum(iou(g.target.get(c), M[c][tgt]) > 0.5 for c in ("left", "right") if vis(c, tgt))
        r["side_n"] = sum(1 for c in ("left", "right") if vis(c, tgt))
        gt_t = M.get("overhead", {}).get(tgt)
        if vis("overhead", tgt):
            tt = info.get("text_target", {}).get("overhead")
            r["id_text"] = None if tt is None and not s.instruction else float(iou(tt, gt_t) > 0.5)
            gtg = info.get("goal_target")
            r["id_goal"] = float(iou(gtg, gt_t) > 0.5) if goal is not None else None
            r["id_consensus"] = float(iou(g.target.get("overhead"), gt_t) > 0.5)
            r["id_gt_backend"] = float(iou(g_gt.target.get("overhead"), gt_t) > 0.5)
        ggm = M.get("goal_overhead", {}).get(tgt)
        if ggm is not None and ggm.any():
            r["iou_ghost_overhead"] = iou(g.ghost_mask.get("overhead"), ggm)
        # propagation latency (episode frames if any, else the same frame at later steps)
        frames = s.frames[1: 1 + args.episode_steps] if len(s.frames) > 1 else [f] * args.prop_steps
        for k, fr in enumerate(frames, start=1):
            t0 = time.perf_counter()
            pb.ground(fr.images, s.instruction, goal, fr.proprio, k, privileged=fr.privileged)
            dt = time.perf_counter() - t0
            (lat_prop if pb.last_info["reason"] == "prop" else lat_reground).append(dt)
        rows.append(r)
        if not args.no_examples:
            im = _ex_image(s, f, g, g_gt, cfg, args.backend)
            cv2.imwrite(str(ex_dir / f"{s.task_id}_{s.seed}_{args.backend}.png"), im[:, :, ::-1])
        print(f"[{si + 1}/{len(scenes)}] {r['scene']}: src={g.source} conf={g.confidence:.2f} "
              f"iou_t_overhead={r.get('iou_t_overhead', float('nan')):.2f} full={lat_full[-1]:.2f}s", flush=True)

    def mean(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)

    summary = {
        "source": src, "backend": args.backend, "n_scenes": len(rows),
        "device": getattr(pb.backend, "device", "cpu"), "dtype": str(getattr(pb.backend, "dtype", "")),
        "load_s": load_s,
        "latency": {
            "full_step0_s": float(np.median(lat_full)) if lat_full else None,
            "reground_s": float(np.median(lat_reground)) if lat_reground else None,
            "prop_ms": float(np.median(lat_prop) * 1000) if lat_prop else None,
            "prop_p95_ms": float(np.percentile(lat_prop, 95) * 1000) if lat_prop else None,
        },
        "iou": {k: mean(k)[0] for k in sorted({k for r in rows for k in r if k.startswith("iou_")})},
        "identity": {k: mean(k) for k in ("id_text", "id_goal", "id_consensus", "id_gt_backend")},
        "split": {
            "visible_overhead": {"n": sum(r["ov_visible"] for r in rows),
                                 "overhead_hits": int(sum(r.get("id_consensus") or 0 for r in rows if r["ov_visible"])),
                                 "side_hits": int(sum(r["side_hits"] for r in rows if r["ov_visible"])),
                                 "side_n": int(sum(r["side_n"] for r in rows if r["ov_visible"]))},
            "hidden_overhead": {"n": sum(not r["ov_visible"] for r in rows),
                                "side_hits": int(sum(r["side_hits"] for r in rows if not r["ov_visible"])),
                                "side_n": int(sum(r["side_n"] for r in rows if not r["ov_visible"]))},
        },
        "rows": rows,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    md = _markdown(summary)
    print(md)
    (cache_dir() / "ghost_bench.json").write_text(json.dumps(summary, indent=1, default=float))
    (cache_dir() / "ghost_bench.md").write_text(md)
    if not args.no_calib and args.backend != "gt":
        calib = calibrate(errs, src, args.backend)
        (cache_dir() / "ghost_noise_calibration.json").write_text(json.dumps(calib, indent=1))
        print("calibration:", json.dumps(calib["augment"]), "->", cache_dir() / "ghost_noise_calibration.json")
        summary["calibration"] = calib
    print("examples ->", ex_dir)
    return summary


def calibrate(errs, src: str, backend: str) -> dict:
    """Mask-error statistics + recommended augmentation. Pixel numbers are at the bench images' native
    width (recorded as image_width); morph/shift have a 2 px floor for the real-camera domain gap."""
    widths = [e["w"] for _, _, e in errs if e]
    out = {"source": src, "backend": backend, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "image_width": int(np.median(widths)) if widths else None, "per_kind": {}}
    allv = {"signed_px": [], "centroid_px": [], "bd_mean": [], "empty": []}
    for kind in ("target", "destination", "robot"):
        es = [e for k, _, e in errs if k == kind and e]
        if not es:
            continue
        hits = [e for e in es if not e["miss"]]
        d = {"n": len(es), "empty_rate": float(np.mean([e["empty"] for e in es])),
             "wrong_rate": float(np.mean([e["wrong"] for e in es]))}
        for key in ("bd_mean", "bd_p95", "signed_px", "centroid_px", "iou"):
            v = [e[key] for e in hits if key in e and np.isfinite(e[key])]
            if v:
                d[key] = {"mean": float(np.mean(v)), "p90": float(np.percentile(np.abs(v) if key == "signed_px"
                                                                                else v, 90))}
        out["per_kind"][kind] = d
        if kind != "robot":
            allv["empty"] += [e["empty"] for e in es]
            for key in ("signed_px", "centroid_px", "bd_mean"):
                allv[key] += [abs(e[key]) for e in hits if key in e and np.isfinite(e[key])]
    p90 = lambda k, dflt: float(np.percentile(allv[k], 90)) if allv[k] else dflt   # noqa: E731
    out["augment"] = {
        "morph_px": int(np.clip(round(max(p90("signed_px", 3.0), p90("bd_mean", 3.0))), 2, 6)),
        "shift_px": int(np.clip(round(p90("centroid_px", 4.0)), 2, 8)),
        "drop_p": float(np.clip(np.mean(allv["empty"]) if allv["empty"] else 0.05, 0.02, 0.25)),
    }
    return out


def _f(x, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.2f}"


def _markdown(s: dict) -> str:
    L = [f"### GHOST perception bench ({s['backend']} vs GT, {s['source']}, n={s['n_scenes']}, "
         f"{s['device']} {s['dtype']})", "",
         "| scene | src | IoU tgt ov/l/r | IoU dst ov/l/r | IoU robot ov/l/r | id text/goal/cons |",
         "|---|---|---|---|---|---|"]
    for r in s["rows"]:
        t = "/".join(_f(r.get(f"iou_t_{c}")) for c in CAMS3)
        d = "/".join(_f(r.get(f"iou_d_{c}")) for c in CAMS3)
        rb = "/".join(_f(r.get(f"iou_r_{c}")) for c in CAMS3)
        i = "/".join("-" if r.get(k) is None else ("Y" if r[k] else "n") for k in ("id_text", "id_goal",
                                                                                   "id_consensus"))
        L.append(f"| {r['scene']} | {r['source']} | {t} | {d} | {rb} | {i} |")
    iu = s["iou"]
    L += ["", "| metric | overhead | left | right |", "|---|---|---|---|"]
    for k, name in (("t", "target IoU"), ("d", "destination IoU"), ("r", "robot IoU")):
        L.append(f"| {name} | " + " | ".join(_f(iu.get(f"iou_{k}_{c}")) for c in CAMS3) + " |")
    idt = s["identity"]
    L += ["", "| target identity | text route | goal route | consensus | (GT backend) |", "|---|---|---|---|---|",
          "| accuracy (n) | " + " | ".join(f"{_f(idt[k][0], True)} ({idt[k][1]})" for k in
                                           ("id_text", "id_goal", "id_consensus", "id_gt_backend")) + " |"]
    sp = s.get("split")
    if sp:
        v, h = sp["visible_overhead"], sp["hidden_overhead"]
        L += ["", f"split by overhead visibility: target visible overhead in {v['n']} scenes -> overhead hits "
                  f"{v['overhead_hits']}/{v['n']}, side hits {v['side_hits']}/{v['side_n']}; hidden overhead in "
                  f"{h['n']} scenes -> side hits {h['side_hits']}/{h['side_n']}"]
    lt = s["latency"]
    L += ["", f"latency: model load {s['load_s']:.1f} s; full grounding step 0 (3 cams + goal) "
              f"{_f(lt['full_step0_s'])} s; re-ground {_f(lt['reground_s'])} s; propagated step "
              f"{_f(lt['prop_ms'])} ms (p95 {_f(lt['prop_p95_ms'])} ms)"]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="sam3", choices=["sam3", "color", "gt"])
    ap.add_argument("--scenes", default="auto", choices=["auto", "samples", "synthetic"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--max-scenes", type=int, default=50)
    ap.add_argument("--episode-steps", type=int, default=60, help="propagation frames for the first synthetic scene")
    ap.add_argument("--prop-steps", type=int, default=5)
    ap.add_argument("--min-gt-px", type=int, default=20, help="skip views where the GT object is smaller (occluded)")
    ap.add_argument("--no-examples", action="store_true")
    ap.add_argument("--no-calib", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
