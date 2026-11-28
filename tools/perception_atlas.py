"""Perception error atlas: the CURRENT camera-path perception (the judged package `submission/teacher`,
`ghost.perception`) against simulator truth, on hidden-like stand-in scenes, with the downstream outcome.

Every episode runs through the judged-like package path unchanged (tools/eval_teacher_submission.run_one,
--state perception). Eval-only hooks on the package's Estimator and Teacher log, side by side with truth:

* step 0 (both tripods + home wrist view): every true part matched to a perceived one (same shape, nearest, < 6 cm):
  position error (xy, z, along a bolt's axis), axis error (bolts: tip->head direction, 180 = flipped) or yaw error
  (flat nuts, mod 60 deg), pose-class and size-class (kit) confusion, misses, phantoms (perceived, no true part);
  fixture x/y/yaw error and every seat's xy error; the plan's goals mapped onto the true parts;
* every wrist re-look: the part's error before and after (and re-looks that found nothing);
* every tripod refresh: tracked parts whose estimate is > 2 cm from where the part really is (stale tracks);
* every teacher phase on a part (approach, descend, close = the grasp aim, carry, insert, release = the in-hand
  estimate when the part is let go): the teacher's own pose of that part (`Teacher.pose`) vs truth;
* the engine's goal evaluation (met / distance) per true goal.

A paired `--state truth` run of the same jobs (no rendering, CPU) gives the points perception costs, so the report
can rank error classes by points lost.

    # fan-out (GPU batch for the camera path, CPU for truth), rows stream to <out>_{cam,truth}.jsonl
    RC_ENGINE=<engine> RC_WEIGHTS_DIR=<det weights> RC_MODAL_GPU=L40S RC_MODAL_GPUS=4 \
        modal run tools/perception_atlas.py --seeds 1200-1211 --out /path/atlas_run1
    # a few episodes locally
    python tools/perception_atlas.py run --tasks cov2_decoy_nut_m30 --seeds 1200 --profile public --out /tmp/a
    # the report (markdown, sorted by points lost)
    python tools/perception_atlas.py report --cam A_cam.jsonl --truth A_truth.jsonl --out notes/PERCEPTION_ATLAS.md

Jobs: every task of the packs (default configs/fastener_tasks_v3 + configs/fastener_tasks_v4) x seeds; the first
half of the seeds on the public scene profile, the second half on the wide profile (--profile swap: the other way
round, so split + swap = every seed on both profiles) (the v4 pack's
profiles/eval.json, tools/gen_standins.py: fixture +-6 cm / +-20 deg, tripods +-2.5 cm / 2.5 deg, clutter).
Measurement only: nothing here changes what the policy does.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "submission" / "teacher")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PACKS = ["configs/fastener_tasks_v3", "configs/fastener_tasks_v4"]
WIDE_PROFILE_PACK = "configs/fastener_tasks_v4"      # its profiles/eval.json is the wide scene profile
MATCH_M = 0.06            # a perceived part is "that" true part when the same shape and within this xy distance
STALE_M = 0.02            # a tracked part this far from its true position after a refresh is a stale track
POSE_NAME = {"lying": "lying", "flat": "lying", "standing": "standing", "tilted": "leaning", "on_edge": "on_edge"}

# ------------------------------------------------------------------ geometry helpers


def _ang(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def part_err(pos, R, t, shape: str) -> dict:
    """Error of an estimate (pos, R) against true part t (PartState, same frame)."""
    import numpy as np
    pos, R = np.asarray(pos, float), np.asarray(R, float)
    tp, tR = np.asarray(t.pos, float), np.asarray(t.R, float)
    d = pos - tp
    out = {"xy": round(float(np.linalg.norm(d[:2])) * 1000, 1), "z": round(float(d[2]) * 1000, 1)}
    tcls = t.cls()
    if shape == "bolt":
        out["axis"] = round(_ang(R[:, 0], tR[:, 0]), 1)                  # tip->head, 180 = head/tip flipped
        out["along"] = round(float(d @ tR[:, 0]) * 1000, 1)
        if tcls == "lying":                                                 # in-plane yaw of a lying bolt (mod 180)
            yp, yt = math.atan2(R[1, 0], R[0, 0]), math.atan2(tR[1, 0], tR[0, 0])
            out["yaw180"] = round(abs((math.degrees(yp - yt) + 90) % 180 - 90), 1)
    elif shape == "nut":
        if tcls == "on_edge":
            a = _ang(R[:, 2], tR[:, 2])
            out["axis"] = round(min(a, 180 - a), 1)
        else:
            yp, yt = math.atan2(R[1, 0], R[0, 0]), math.atan2(tR[1, 0], tR[0, 0])
            out["yaw60"] = round(abs((math.degrees(yp - yt) + 30) % 60 - 30), 1)
    else:
        a = _ang(R[:, 2], tR[:, 2])
        out["tilt"] = round(min(a, 180 - a), 1)
    return out


def assign(perc: dict, truth: dict, taken_p=(), taken_t=()) -> list[tuple[str, str, float]]:
    """Greedy nearest same-shape pairs (perceived name, true name, xy distance) under MATCH_M."""
    import numpy as np
    pairs = sorted((float(np.linalg.norm(np.asarray(p.pos)[:2] - np.asarray(t.pos)[:2])), pn, tn)
                   for pn, p in perc.items() if pn not in taken_p
                   for tn, t in truth.items() if tn not in taken_t and p.shape == t.shape)
    used_p, used_t, out = set(), set(), []
    for d, pn, tn in pairs:
        if d < MATCH_M and pn not in used_p and tn not in used_t:
            out.append((pn, tn, d))
            used_p.add(pn)
            used_t.add(tn)
    return out


# ------------------------------------------------------------------ recorder (eval-only hooks)

_REC: dict | None = None
_W: dict = {}


def _truth(step: int):
    src = _REC.get("_src")
    if src is None:
        from rc.oracle.fastener_state import TruthSource
        src = _REC["_src"] = TruthSource(_W["m"]._W["cell"])
    return src.observe(step)


def _on_first_full(est, step: int) -> None:
    import numpy as np
    st = est._out(est.state)
    tr = _truth(step)
    rec = _REC
    pairs = assign(st.parts, tr.parts)
    rec["map"] = {pn: tn for pn, tn, _ in pairs}
    inv = {tn: pn for pn, tn, _ in pairs}
    goal_parts = {g.part for g in tr.goals} | {g.on for g in tr.goals if g.on}
    parts = []
    for tn, t in tr.parts.items():
        row = {"true": tn, "kit": t.kit_id, "shape": t.shape, "pose": POSE_NAME.get(t.cls(), t.cls()),
               "goal": tn in goal_parts}
        pn = inv.get(tn)
        if pn is None:
            near = [(float(np.linalg.norm(np.asarray(p.pos)[:2] - t.pos[:2])), p.kit_id) for p in st.parts.values()]
            row["missed"] = True
            row["nearest_any_mm"] = round(min(near)[0] * 1000, 1) if near else None
        else:
            p = st.parts[pn]
            row.update({"perc": pn, "kit_perc": p.kit_id, "pose_perc": POSE_NAME.get(p.cls(), p.cls()),
                        "conf": round(float(p.confidence), 3), "err": part_err(p.pos, p.R, t, t.shape)})
        parts.append(row)
    phantoms = []
    for pn, p in st.parts.items():
        if pn in rec["map"]:
            continue
        near = [(float(np.linalg.norm(np.asarray(p.pos)[:2] - t.pos[:2])), tn, t.kit_id) for tn, t in tr.parts.items()]
        d, tn, kit = min(near) if near else (9.9, "", "")
        phantoms.append({"perc": pn, "kit_perc": p.kit_id, "pose_perc": POSE_NAME.get(p.cls(), p.cls()),
                         "conf": round(float(p.confidence), 3), "nearest_true": tn, "nearest_kit": kit,
                         "nearest_mm": round(d * 1000, 1),
                         "pos": [round(float(v), 4) for v in p.pos]})
    fx, tf = st.fixture, tr.fixture
    seats = {}
    for sid, ts in tr.seats.items():
        ps = st.seats.get(sid)
        if ps is not None:
            seats[sid] = round(float(np.linalg.norm(np.asarray(ps.xy, float) - np.asarray(ts.xy, float))) * 1000, 1)
    dyaw = (math.degrees(float(fx.yaw) - float(tf.yaw)) + 180) % 360 - 180
    rec["step0"] = {"parts": parts, "phantoms": phantoms,
                    "fixture": {"dx": round((fx.x - tf.x) * 1000, 1), "dy": round((fx.y - tf.y) * 1000, 1),
                                "xy": round(math.hypot(fx.x - tf.x, fx.y - tf.y) * 1000, 1),
                                "yaw_deg": round(dyaw, 2)},
                    "seats": seats,
                    "plan": [[rec["map"].get(g.part, "?" + g.part), g.seat, rec["map"].get(g.on, g.on) if g.on else ""]
                             for g in (st.goals or [])],
                    "truth_goals": [[g.part, g.seat, g.on] for g in tr.goals]}


def _on_full(est, step: int) -> None:
    """A tripod refresh: name the new perceived parts, flag stale tracks (estimate far from the true part)."""
    import numpy as np
    st = est._out(est.state)
    tr = _truth(step)
    rec = _REC
    m = rec.setdefault("map", {})
    new = {pn: p for pn, p in st.parts.items() if pn not in m}
    if new:
        for pn, tn, _ in assign(new, tr.parts, taken_t=set(m.values())):
            m[pn] = tn
            rec.setdefault("late_named", []).append([step, pn, tn])
        for pn in new:
            if pn not in m:
                rec.setdefault("late_phantoms", []).append([step, pn, st.parts[pn].kit_id])
    held = getattr(est, "held", None)
    for pn, p in st.parts.items():
        tn = m.get(pn)
        if tn is None or tn not in tr.parts or pn == held:
            continue
        d = float(np.linalg.norm(np.asarray(p.pos)[:2] - tr.parts[tn].pos[:2]))
        rec["refresh_checks"] = rec.get("refresh_checks", 0) + 1
        if d > STALE_M:
            rec.setdefault("stale", []).append([step, pn, tn, round(d * 1000, 1)])


def _err_named(est_state, pn: str, step: int) -> dict | None:
    tn = _REC.get("map", {}).get(pn)
    if tn is None:
        return None
    tr = _truth(step)
    t = tr.parts.get(tn)
    p = est_state.parts.get(pn)
    if t is None or p is None:
        return None
    return part_err(p.pos, p.R, t, t.shape)


def _patch() -> None:
    from ghost import perception as gp
    import ghost.fastener_teacher as ft
    E = gp.Estimator
    if getattr(E, "_atlas", False):
        return
    E._atlas = True
    o_full, o_relook = E._full, E._wrist_relook

    def _full(self, obs, step, first):
        o_full(self, obs, step, first)
        if _REC is None:
            return
        try:
            (_on_first_full if first else _on_full)(self, step)
        except Exception as exc:  # noqa: BLE001
            _REC.setdefault("hook_errors", []).append(f"full {exc!r}")

    def _wrist_relook(self, obs, step, name):
        before = None
        if _REC is not None:
            try:
                before = _err_named(self._out(self.state), name, step)
            except Exception:  # noqa: BLE001
                pass
        ok = o_relook(self, obs, step, name)
        if _REC is not None:
            try:
                st = self._out(self.state)
                after = _err_named(st, name, step)
                k = _REC.setdefault("relook_n", {})
                k[name] = k.get(name, 0) + 1
                last = next((x for x in reversed(self.log) if x.get("part") == name and str(x.get("kind", "")).startswith("relook")), {})
                _REC.setdefault("relooks", []).append({
                    "step": step, "perc": name, "true": _REC.get("map", {}).get(name), "i": k[name], "ok": bool(ok),
                    "kit_perc": st.parts[name].kit_id if name in st.parts else None,
                    "before": before, "after": after, "moved_mm": round(1000 * float(last.get("moved_m") or 0), 1),
                    "wrist_cls": last.get("wrist_cls")})
            except Exception as exc:  # noqa: BLE001
                _REC.setdefault("hook_errors", []).append(f"relook {exc!r}")
        return ok

    E._full, E._wrist_relook = _full, _wrist_relook
    T = ft.Teacher
    o_phase = T._set_phase

    def _set_phase(self, name):
        o_phase(self, name)
        if _REC is None or ":" not in name:
            return
        try:
            ph, pn = name.split(":", 1)
            if pn not in self.s.parts:
                return
            pos, R = self.pose(pn)
            tn = _REC.get("map", {}).get(pn)
            row = {"step": int(self.step), "phase": ph, "perc": pn, "true": tn, "held": self.held == pn,
                   "kit_perc": self.s.parts[pn].kit_id}
            tr = _truth(int(self.step))
            if tn is not None and tn in tr.parts:
                t = tr.parts[tn]
                row["err"] = part_err(pos, R, t, t.shape)
                row["pose_true"] = POSE_NAME.get(t.cls(), t.cls())
            _REC.setdefault("phases", []).append(row)
        except Exception as exc:  # noqa: BLE001
            _REC.setdefault("hook_errors", []).append(f"phase {exc!r}")

    T._set_phase = _set_phase


# ------------------------------------------------------------------ worker


def init_worker(state: str, packs: list[str], wide_pack: str) -> None:
    import eval_teacher_submission as m
    m._init(state, packs[0], state == "perception", "official", False, "")
    from tools.fastener_pack import register_pack
    for p in packs[1:]:
        register_pack(p)
    from rc_engine.tasks import variation
    if variation.load_eval_profile(wide_pack) is None:
        raise SystemExit(f"{wide_pack}: no profiles/eval.json")
    _W.update(m=m, state=state)
    if state == "perception":
        sys.path.insert(0, str(ROOT / "submission" / "teacher" / "ghost" / "perception"))
        _patch()


def run_job(job) -> dict:
    """job = [task, seed, profile]; profile public | wide."""
    global _REC
    task, seed, profile = job[0], int(job[1]), job[2]
    m = _W["m"]
    cell = m._W["cell"]
    t0 = time.time()
    try:
        cell._get(task).profile = "eval" if profile == "wide" else "public"
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "profile": profile, "state": _W["state"], "points": 0.0, "success": False,
                "error": f"setup {exc!r}", "steps": 0}
    _REC = {} if _W["state"] == "perception" else None
    try:
        r = m.run_one((task, seed, False))
    finally:
        rec, _REC = _REC, None
    r["profile"], r["state"] = profile, _W["state"]
    r["wall_s"] = round(time.time() - t0, 1)
    try:
        e = cell.env
        r["truth_goals"] = [{"part": g.part, "seat": g.seat or "", "on": g.on or "",
                             "kit": e._parts[g.part].part.part_id if g.part in e._parts else ""} for g in e.task.goals]
        ps = getattr(e, "protective_stop", None)
        r["protective_stop"] = dict(ps) if ps else r.get("protective_stop")
    except Exception as exc:  # noqa: BLE001
        r["meta_error"] = repr(exc)
    if rec is not None:
        rec.pop("_src", None)
        r["atlas"] = rec
    return r


def make_jobs(packs: list[str], seeds: list[int], tasks: str = "", profile: str = "split") -> list[list]:
    from tools.fastener_pack import pack_ids
    ids = [t for p in packs for t in pack_ids(ROOT / p)]
    if tasks:
        ids = [t for t in ids if t in tasks.split(",")]
    half = seeds[len(seeds) // 2] if len(seeds) > 1 else None
    out = []
    for t in ids:
        for s in seeds:
            second = half is not None and s >= half
            prof = (("wide" if second else "public") if profile == "split" else
                    ("public" if second else "wide") if profile == "swap" else profile)
            out.append([t, s, prof])
    return out


# ------------------------------------------------------------------ Modal fan-out (optional dependency)

try:
    import modal  # type: ignore
except ImportError:     # the report and local runs need no Modal
    modal = None

if modal is not None:
    ENGINE = Path(os.environ.get("RC_ENGINE", "/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine"))
    WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR", "/home/deploy/team/weights-det-real-v3/det_real_v3"))
    GPU = os.environ.get("RC_MODAL_GPU", "L40S") or None
    GPU_SPEC = GPU.split(",") if GPU and "," in GPU else GPU      # a comma list = fallback types
    PROCS = int(os.environ.get("RC_MODAL_PROCS", "12"))
    GPUS = int(os.environ.get("RC_MODAL_GPUS", "4"))
    CPU_MAX = int(os.environ.get("RC_MODAL_MAX", "64"))
    IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", ".cache",
              "**/.cache", "notes"]

    def _image(gpu: bool):
        return (modal.Image.debian_slim(python_version="3.12")
                .apt_install("libgl1", "libegl1", "libosmesa6", "libglib2.0-0", "libgomp1")
                .pip_install("torch==2.15.0", "torchvision==0.29.2",
                             index_url=None if gpu else "https://download.pytorch.org/whl/cpu")
                .pip_install("mujoco==4.0.1", "numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                             "scipy==1.18.1", "pyyaml==6.0.4", "ultralytics==8.4.216")
                .env({"RC_ENGINE": "/engine", "RC_WEIGHTS_DIR": "/weights", "RC_STORE": "/tmp/rc",
                      "OMP_NUM_THREADS": "2", "MUJOCO_GL": "egl" if gpu else "osmesa",
                      "PYOPENGL_PLATFORM": "egl" if gpu else "osmesa", "YOLO_OFFLINE": "1"})
                .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
                .add_local_dir(str(WEIGHTS), "/weights", ignore=IGNORE)
                .add_local_dir(str(ROOT), "/repo", ignore=IGNORE))

    app = modal.App("ghost-perception-atlas")
    _READY: dict = {}

    def _remote_init(state, packs, wide):
        os.chdir("/repo")
        for p in ("/repo", "/repo/tools", "/repo/submission/teacher"):
            if p not in sys.path:
                sys.path.insert(0, p)
        init_worker(state, packs, wide)

    def _pool_run(job):
        try:
            r = run_job(job)
        except Exception as exc:  # noqa: BLE001
            r = {"task": job[0], "seed": job[1], "profile": job[2], "state": _W.get("state"),
                 "error": f"worker {exc!r}", "trace": traceback.format_exc()[-1200:], "points": 0.0,
                 "success": False, "steps": 0}
        r["host"] = os.uname().nodename
        return r

    @app.function(image=_image(True), cpu=float(PROCS + 2), memory=4096 * PROCS, timeout=6 * 3600, gpu=GPU_SPEC,
                  max_containers=GPUS)
    def cam_batch(jobs: list, packs: list, wide: str):
        """Camera-path episodes, PROCS spawn workers sharing one GPU (EGL rendering + the detector)."""
        from multiprocessing import get_context
        os.chdir("/repo")
        with get_context("spawn").Pool(PROCS, initializer=_remote_init, initargs=("perception", packs, wide),
                                       maxtasksperchild=10) as pool:
            for r in pool.imap_unordered(_pool_run, jobs):
                yield r

    @app.function(image=_image(False), cpu=2.0, memory=4096, timeout=3600, max_containers=CPU_MAX, retries=1)
    def truth_episode(job: list, packs: list, wide: str) -> dict:
        if _READY.get("k") is None:
            _remote_init("truth", packs, wide)
            _READY["k"] = 1
        return _pool_run(job)

    @app.local_entrypoint()
    def main(seeds: str = "1200-1211", packs: str = ",".join(PACKS), tasks: str = "", profile: str = "split",
             out: str = "", which: str = "cam,truth", limit: int = 0):
        from eval_fastener import parse_seeds
        pk = packs.split(",")
        jobs = make_jobs(pk, parse_seeds(seeds), tasks, profile)
        if limit:
            jobs = jobs[:limit]
        base = Path(out or f"/home/deploy/team/results/atlas_{int(time.time())}")
        base.parent.mkdir(parents=True, exist_ok=True)
        import queue
        import threading
        q: queue.Queue = queue.Queue()
        files, done = {}, {}
        for kind in which.split(","):
            jl = Path(f"{base}_{kind}.jsonl")
            files[kind] = jl
            done[kind] = set()
            if jl.exists():
                for line in jl.read_text().splitlines():
                    r = json.loads(line)
                    if not str(r.get("error", "")).startswith("worker"):
                        done[kind].add((r["task"], int(r["seed"]), r["profile"]))
        threads = []
        print(f"[atlas] {len(jobs)} jobs x {which}; engine={ENGINE} weights={WEIGHTS} gpu={GPU} x{GPUS} procs={PROCS}",
              flush=True)
        if "cam" in files:
            todo = [j for j in jobs if (j[0], j[1], j[2]) not in done["cam"]]
            todo.sort(key=lambda j: (j[2] != "wide", j[0]))
            chunks = [todo[i::GPUS] for i in range(GPUS)]

            def pump(chunk):
                try:
                    for r in cam_batch.remote_gen(chunk, pk, WIDE_PROFILE_PACK):
                        q.put(("cam", r))
                except Exception as exc:  # noqa: BLE001
                    q.put(("cam", exc))
                q.put(("cam", None))
            threads += [threading.Thread(target=pump, args=(c,), daemon=True) for c in chunks if c]
        if "truth" in files:
            todo_t = [j for j in jobs if (j[0], j[1], j[2]) not in done["truth"]]

            def pump_t():
                try:
                    for r in truth_episode.map(todo_t, kwargs={"packs": pk, "wide": WIDE_PROFILE_PACK},
                                               order_outputs=False, return_exceptions=True):
                        q.put(("truth", r))
                except Exception as exc:  # noqa: BLE001
                    q.put(("truth", exc))
                q.put(("truth", None))
            if todo_t:
                threads.append(threading.Thread(target=pump_t, daemon=True))
        for t in threads:
            t.start()
        left, t0, n = len(threads), time.time(), Counter()
        fhs = {k: v.open("a") for k, v in files.items()}
        while left:
            kind, r = q.get()
            if r is None:
                left -= 1
                continue
            if isinstance(r, Exception):
                print(f"[atlas] {kind} error: {r!r}", flush=True)
                continue
            fhs[kind].write(json.dumps(r, default=str) + "\n")
            fhs[kind].flush()
            n[kind] += 1
            print(f"[atlas] {kind:5s} {n[kind]:4d} {r['task'][:28]:28s} s{r['seed']} {r['profile']:6s} "
                  f"{'OK ' if r.get('success') else 'no '} {float(r.get('points') or 0):6.1f} wall {r.get('wall_s')} "
                  f"{r.get('error', '')[:80]} t={time.time() - t0:.0f}s", flush=True)
        for fh in fhs.values():
            fh.close()
        print(f"[atlas] DONE {dict(n)} in {time.time() - t0:.0f}s ->", ", ".join(map(str, files.values())), flush=True)


# ------------------------------------------------------------------ report

def _load(paths: list[str]) -> list[dict]:
    rows = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["task"], int(r["seed"]), r["profile"])] = r
    return list(rows.values())


def _q(v: list[float], q: float) -> float:
    import numpy as np
    return float(np.percentile(v, q)) if v else float("nan")


def _mp(v: list[float]) -> str:
    v = [abs(x) for x in v if x is not None]
    return f"{_q(v, 50):.1f} / {_q(v, 90):.1f}" if v else "-"


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.0f}%" if b else "-"


def _perp(e: dict | None) -> float | None:
    """Horizontal error across a bolt's axis (xy with the along-axis part removed); xy for nuts and washers."""
    if not e:
        return None
    if "along" not in e:
        return e["xy"]
    return math.sqrt(max(0.0, e["xy"] ** 2 - min(abs(e["along"]), e["xy"]) ** 2))


def _aim_bad(c: dict | None) -> bool:
    if c is None:
        return False
    return (_perp(c) > TH["aim_mm"] or abs(c.get("along", 0.0)) > TH["aim_along_mm"]
            or TH["aim_axis_deg"] < c.get("axis", 0) < 160)


# thresholds for the per-goal error chain (mm / deg); chosen from the skills' tolerances, see notes
TH = {"seat_mm": 4.0, "aim_mm": 6.0, "aim_along_mm": 15.0, "aim_axis_deg": 20.0, "inhand_mm": 4.0, "step0_mm": 8.0}


def goal_rows(r: dict) -> list[dict]:
    """One row per true goal of a camera episode: the goal part's error chain and the first error class."""
    a = r.get("atlas") or {}
    s0 = a.get("step0") or {}
    by_true = {p["true"]: p for p in s0.get("parts", [])}
    inv = {tn: pn for pn, tn in (a.get("map") or {}).items()}
    met = {(g["part"], g["seat"]): g for g in r.get("goals", [])}
    fmap = a.get("map") or {}
    # plan entries name perceived parts; "?pN" = not matched at step 0: resolve with the final map (named later)
    plan = [[fmap.get(x[0][1:], x[0]) if x[0].startswith("?") else x[0], x[1],
             fmap.get(x[2][1:], x[2]) if x[2].startswith("?") else x[2], x[0]] for x in (s0.get("plan") or [])]
    phantoms = {p["perc"] for p in s0.get("phantoms", [])}
    # a true part with a same-shape phantom whose nearest true part is it: seen, but put > 6 cm away
    misloc = {p["nearest_true"] for p in s0.get("phantoms", []) if p.get("nearest_mm", 1e9) < 300
              and p["kit_perc"].split("_")[0] == (by_true.get(p["nearest_true"], {}).get("shape"))}
    out = []
    for g in r.get("truth_goals") or []:
        seat = g["seat"] or ("on:" + g["on"])
        ev = met.get((g["part"], seat))
        p0 = by_true.get(g["part"], {})
        pn = inv.get(g["part"])
        ph = [x for x in a.get("phases", []) if x.get("true") == g["part"] and "err" in x]
        close = [x for x in ph if x["phase"] == "close"]
        rel = [x for x in ph if x["phase"] == "release" and x.get("held")]
        relooks = [x for x in a.get("relooks", []) if x.get("true") == g["part"]]
        planned = [x for x in plan if x[1] == g["seat"] and (x[2] or "") == (g["on"] or "")]
        plan_ok = any(x[0] == g["part"] for x in planned)
        mine = [x for x in plan if x[0] == g["part"]]
        plan_kind = ("ok" if plan_ok else "empty plan" if not plan else
                     "part planned to another destination" if mine else
                     "destination planned for another part" if planned else "goal absent from plan")
        targeted_phantom = any(x[3].startswith("?") and x[0] == x[3] and x[3][1:] in phantoms for x in planned) \
            and not plan_ok
        seat_err = (s0.get("seats") or {}).get(g["seat"]) if g["seat"] and g["seat"] != "tray" else None
        stale = [x for x in a.get("stale", []) if x[2] == g["part"]]
        row = {"task": r["task"], "seed": r["seed"], "profile": r["profile"], "part": g["part"], "kit": g.get("kit") or p0.get("kit"),
               "pose": p0.get("pose", "?"), "seat": seat, "met": bool(ev and ev.get("met")),
               "dist_mm": round(1000 * float(ev["distance"]), 1) if ev else None,
               "missed": bool(p0.get("missed")), "mislocated": bool(p0.get("missed")) and g["part"] in misloc,
               "partner": g["on"] or "", "partner_kit": by_true.get(g["on"], {}).get("kit", ""),
               "partner_pose": by_true.get(g["on"], {}).get("pose", ""),
               "partner_missed": bool(g["on"] and by_true.get(g["on"], {}).get("missed")),
               "partner_size_conf": bool(g["on"] and by_true.get(g["on"], {}).get("kit_perc")
                                         and by_true[g["on"]]["kit_perc"] != by_true[g["on"]]["kit"]),
               "size_conf": bool(p0.get("kit_perc") and p0["kit_perc"] != p0["kit"]),
               "pose_conf": bool(p0.get("pose_perc") and p0["pose_perc"] != p0["pose"]),
               "step0": p0.get("err"), "relooks": [x.get("after") for x in relooks if x.get("after")],
               "relook_fail": sum(1 for x in relooks if not x.get("ok")),
               "close": close[-1]["err"] if close else None, "release": rel[-1]["err"] if rel else None,
               "seat_err": seat_err, "plan_ok": plan_ok, "plan_kind": plan_kind, "phantom_target": targeted_phantom, "stale": len(stale),
               "stale_max_mm": max([x[3] for x in stale], default=0.0), "n_close": len(close),
               "perc": pn, "end": r.get("end_reason"), "error": r.get("error")}
        # final kit perceived for this part (after re-look resizing)
        kp = [x.get("kit_perc") for x in a.get("relooks", []) if x.get("true") == g["part"] and x.get("kit_perc")]
        row["size_conf_final"] = bool(kp and kp[-1] != row["kit"]) if kp else row["size_conf"]
        row["cls"] = classify_goal(row)
        out.append(row)
    return out


def classify_goal(g: dict) -> str:
    """First error in the chain detect -> size -> plan -> seat -> grasp aim -> in-hand -> stale, for an unmet goal."""
    if g["met"]:
        return "met"
    if g.get("error"):
        return "crash"
    if g.get("end") == "protective_stop":
        return "safety stop"
    kp = f"{g['kit']}/{g['pose']}"
    if g["missed"]:
        return f"{'mislocated > 6 cm' if g.get('mislocated') else 'not detected'} at step 0: {kp}"
    if g.get("partner_missed"):
        return f"partner part missed/mislocated at step 0: {g['partner_kit']}/{g['partner_pose']} (goal {g['kit']})"
    if g.get("partner_size_conf"):
        return f"partner size class wrong: {g['partner_kit']}"
    if g["size_conf_final"]:
        return f"size class wrong: {g['kit']}"
    if g["phantom_target"]:
        return "plan targets a phantom"
    if not g["plan_ok"]:
        return f"planner (step-0 parts right): {g.get('plan_kind')}"
    if g["seat_err"] is not None and g["seat_err"] > TH["seat_mm"]:
        return "seat/fixture error"
    c = g.get("close")
    if _aim_bad(c):
        return f"grasp aim error: {kp}"
    if c is not None and c.get("axis", 0) >= 160:
        return f"bolt head/tip flipped: {g['kit']}"
    if c is None and g["step0"] is not None and g["step0"]["xy"] > TH["step0_mm"]:
        return f"step-0 error, never grasped: {kp}"
    rl = g.get("release")
    if rl is not None and rl["xy"] > TH["inhand_mm"]:
        return f"in-hand error at release: {kp}"
    if g.get("n_close", 0) >= 3:
        return f"grasp loop (3+ grasp tries, aim ok): {kp}"
    if g["stale"]:
        return "track jumped to a far detection (> 10 cm)" if g.get("stale_max_mm", 0) > 100 else "stale track (2-10 cm)"
    if c is None:
        return f"never grasped (no perception error found): {kp}"
    return f"no perception error found (controller): {kp}"


def report(cam_paths: list[str], truth_paths: list[str], out: str, title_note: str = "") -> str:
    import numpy as np
    cam = _load(cam_paths)
    tru = {(r["task"], int(r["seed"]), r["profile"]): r for r in _load(truth_paths)} if truth_paths else {}
    L: list[str] = []
    n = len(cam)
    pts_cam = [float(r.get("points") or 0) for r in cam]
    paired = [(r, tru[(r["task"], int(r["seed"]), r["profile"])]) for r in cam if (r["task"], int(r["seed"]), r["profile"]) in tru]
    L.append("# Perception error atlas (camera path vs truth, hidden-like stand-ins)\n")
    if title_note:
        L.append(title_note + "\n")
    L.append(f"Episodes: {n} camera-path ({Counter(r['profile'] for r in cam)}), {len(tru)} truth; paired {len(paired)}. "
             f"Crashed/errored camera episodes: {sum(1 for r in cam if r.get('error'))}.\n")
    if paired:
        pc = np.mean([float(c.get("points") or 0) for c, _ in paired])
        pt = np.mean([float(t.get("points") or 0) for _, t in paired])
        sc = np.mean([bool(c.get("success")) for c, _ in paired])
        st = np.mean([bool(t.get("success")) for _, t in paired])
        L.append(f"Paired means: truth {pt:.1f} pts ({100 * st:.0f}% success) vs camera {pc:.1f} pts ({100 * sc:.0f}%); "
                 f"perception costs {pt - pc:.1f} pts/episode.\n")
        for prof in ("public", "wide"):
            pp = [(c, t) for c, t in paired if c["profile"] == prof]
            if pp:
                L.append(f"- {prof}: n={len(pp)}, truth {np.mean([float(t.get('points') or 0) for _, t in pp]):.1f} vs camera "
                         f"{np.mean([float(c.get('points') or 0) for c, _ in pp]):.1f} pts; success "
                         f"{_pct(sum(bool(t.get('success')) for _, t in pp), len(pp))} vs {_pct(sum(bool(c.get('success')) for c, _ in pp), len(pp))}")
        L.append("")
    else:
        L.append(f"Camera mean {np.mean(pts_cam):.1f} pts (no truth pairing).\n")

    # ---------------- 1. points lost by error class
    G, soft = [], []
    for r in cam:
        gr = goal_rows(r)
        t = tru.get((r["task"], int(r["seed"]), r["profile"]))
        loss = max(0.0, float(t.get("points") or 0) - float(r.get("points") or 0)) if t else None
        t_met = {(g["part"], g["seat"]) for g in (t or {}).get("goals", []) if g.get("met")} if t else set()
        unmet = [g for g in gr if not g["met"]]
        attributable = [g for g in unmet if (g["part"], g["seat"]) in t_met] or unmet
        for g in gr:
            g["truth_met"] = (g["part"], g["seat"]) in t_met if t else None
            g["loss"] = (loss / len(attributable)) if (loss and g in attributable) else 0.0
        if loss and not attributable:
            soft.append((r, loss))
        G += gr
    L.append("## 1. Error classes ranked by points lost\n")
    L.append("Each unmet goal of a camera episode gets the FIRST error in its chain (missed at step 0 -> size class -> "
             "plan -> seat/fixture -> grasp aim (teacher's estimate at gripper close vs truth: > "
             f"{TH['aim_mm']:.0f} mm across a bolt's axis / any direction for nuts and washers, along a bolt's axis > "
             f"{TH['aim_along_mm']:.0f} mm, or axis > {TH['aim_axis_deg']:.0f} deg) -> in-hand at release (> {TH['inhand_mm']:.0f} mm) -> "
             f"stale track). Points lost = truth-run points minus camera points of the same (task, seed, profile), split "
             "over the episode's goals that truth met and the camera missed. `truth also unmet` = goals the truth run "
             "missed too (not perception).\n")
    by = defaultdict(lambda: {"n": 0, "loss": 0.0, "eps": set(), "truth_unmet": 0, "pub": 0, "wide": 0})
    for g in G:
        if g["met"]:
            continue
        b = by[g["cls"]]
        b["n"] += 1
        b["loss"] += g["loss"]
        b["eps"].add((g["task"], g["seed"], g["profile"]))
        b["truth_unmet"] += int(g["truth_met"] is False)
        b["pub" if g["profile"] == "public" else "wide"] += 1
    if soft:
        b = by["all goals met, fewer points (precision / speed / extra moves)"]
        b["loss"] = sum(x[1] for x in soft)
        b["eps"] = {(r["task"], r["seed"], r["profile"]) for r, _ in soft}
        b["pub"] = sum(1 for r, _ in soft if r["profile"] == "public")
        b["wide"] = len(soft) - b["pub"]
    n_goals = len(G)
    L.append("| rank | error class | unmet goals | of which truth also unmet | public / wide | episodes | points lost (sum) | pts lost / episode (all eps) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for i, (k, b) in enumerate(sorted(by.items(), key=lambda kv: (-kv[1]["loss"], -kv[1]["n"])), 1):
        L.append(f"| {i} | {k} | {b['n']} | {b['truth_unmet']} | {b['pub']} / {b['wide']} | {len(b['eps'])} | {b['loss']:.0f} | {b['loss'] / max(n, 1):.2f} |")
    L.append(f"\nGoals: {n_goals}, met {sum(g['met'] for g in G)} ({_pct(sum(g['met'] for g in G), n_goals)}); "
             f"truth run met {sum(1 for g in G if g['truth_met'])}.\n")

    # coarse family roll-up
    fam = defaultdict(lambda: [0, 0.0])
    for k, b in by.items():
        f = k.split(":")[0]
        fam[f][0] += b["n"]
        fam[f][1] += b["loss"]
    L.append("### Roll-up by error family\n")
    L.append("| family | unmet goals | points lost | pts lost / episode |")
    L.append("|---|---|---|---|")
    for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1]):
        L.append(f"| {k} | {v[0]} | {v[1]:.0f} | {v[1] / max(n, 1):.2f} |")
    L.append("")
    kitfam = defaultdict(float)
    for k, b in by.items():
        if ": " in k and "/" in k.split(": ", 1)[1]:
            kitfam[k.split(": ", 1)[1].split(" ")[0]] += b["loss"]
    L.append("By goal part kind/pose (perception classes only): " + "; ".join(
        f"{k} {v:.0f}" for k, v in sorted(kitfam.items(), key=lambda kv: -kv[1])[:14]) + "\n")

    # ---------------- 2. atlas per kit x pose x profile
    L.append("## 2. Per part kind x start pose x profile (all true parts at step 0; goal-part rows for outcome)\n")
    L.append("Errors are median / p90 of |value|; xy in mm; axis = bolt tip->head direction error in deg (lying/standing/"
             "leaning), yaw = flat-nut yaw mod 60 deg or lying-bolt yaw mod 180. `relook` = error after a wrist re-look "
             "(#1 = first, last = the last one before the grasp); `aim` = teacher's estimate at gripper close; "
             "`release` = in-hand estimate (palm x grasp frame) when the part is let go. Rates over the step-0 instances "
             "of that bucket.\n")
    parts = defaultdict(list)
    for r in cam:
        a = r.get("atlas") or {}
        for p in (a.get("step0") or {}).get("parts", []):
            parts[(p["kit"], p["pose"], r["profile"])].append((r, p))
    gb = defaultdict(list)
    for g in G:
        gb[(g["kit"], g["pose"], g["profile"])].append(g)
    L.append("| kit | pose | profile | n | miss | size conf | pose conf | step-0 xy | step-0 across/along (bolts) | step-0 axis/yaw | relook #1 xy | relook last xy | aim xy | aim across/along (bolts) | aim axis/yaw | release xy | release axis/yaw | goals | goal met | truth met (paired) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    order = {"bolt": 0, "nut": 1, "washer": 2}

    def kkey(k):
        kit = k[0]
        sh = kit.split("_")[0]
        size = int("".join(c for c in kit.split("_m")[1].split("x")[0] if c.isdigit())) if "_m" in kit else 0
        return (order.get(sh, 9), size, k[1], k[2])
    for key in sorted(set(parts) | set(gb), key=kkey):
        items = parts.get(key, [])
        nn = len(items)
        found = [p for _, p in items if not p.get("missed")]
        ang = lambda e: e.get("axis", e.get("yaw60", e.get("yaw180")))  # noqa: E731
        s0xy = [p["err"]["xy"] for p in found]
        s0pa = _mp([_perp(p["err"]) for p in found if "along" in p["err"]]) + " ; " + \
            _mp([p["err"]["along"] for p in found if "along" in p["err"]]) if key[0].startswith("bolt") else "-"
        s0a = [ang(p["err"]) for p in found if ang(p["err"]) is not None]
        rl1, rll, aim, aima, rel, rela, aimp, aiml = [], [], [], [], [], [], [], []
        for r, p in items:
            a = r.get("atlas") or {}
            rls = [x for x in a.get("relooks", []) if x.get("true") == p["true"] and x.get("after")]
            if rls:
                rl1.append(rls[0]["after"]["xy"])
            ph = [x for x in a.get("phases", []) if x.get("true") == p["true"] and "err" in x]
            cl = [x for x in ph if x["phase"] == "close"]
            if cl:
                last_rl = [x for x in rls if x["step"] <= cl[0]["step"]]
                if last_rl:
                    rll.append(last_rl[-1]["after"]["xy"])
                aim.append(cl[0]["err"]["xy"])
                if "along" in cl[0]["err"]:
                    aimp.append(_perp(cl[0]["err"]))
                    aiml.append(cl[0]["err"]["along"])
                if ang(cl[0]["err"]) is not None:
                    aima.append(ang(cl[0]["err"]))
            rs = [x for x in ph if x["phase"] == "release" and x.get("held")]
            if rs:
                rel.append(rs[-1]["err"]["xy"])
                if ang(rs[-1]["err"]) is not None:
                    rela.append(ang(rs[-1]["err"]))
        gg = gb.get(key, [])
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {nn} | {_pct(sum(1 for _, p in items if p.get('missed')), nn)} ({sum(1 for r, p in items if p.get('missed') and any(f.get('nearest_true') == p['true'] and f.get('nearest_mm', 1e9) < 300 for f in ((r.get('atlas') or {}).get('step0') or {}).get('phantoms', [])))} misloc) | "
                 f"{_pct(sum(1 for p in found if p['kit_perc'] != p['kit']), len(found))} | "
                 f"{_pct(sum(1 for p in found if p['pose_perc'] != p['pose']), len(found))} | {_mp(s0xy)} | {s0pa} | {_mp(s0a)} | "
                 f"{_mp(rl1)} | {_mp(rll)} | {_mp(aim)} | "
                 f"{(_mp(aimp) + ' ; ' + _mp(aiml)) if aimp else '-'} | {_mp(aima)} | {_mp(rel)} | {_mp(rela)} | {len(gg)} | "
                 f"{_pct(sum(g['met'] for g in gg), len(gg))} | "
                 f"{_pct(sum(1 for g in gg if g['truth_met']), sum(1 for g in gg if g['truth_met'] is not None))} |")
    L.append("")

    # ---------------- 2b. signed bias of bolt estimates along the axis (+ = toward the head)
    L.append("## 2b. Signed bolt error along its axis (mm, + = toward the head; median, share > 0, n)\n")
    L.append("First value of each part per episode. A consistent sign is a calibration bias, not noise.\n")
    L.append("| kit | start pose | step 0 | 1st wrist re-look | aim (close) | in-hand at 1st release |")
    L.append("|---|---|---|---|---|---|")
    sb = defaultdict(lambda: ([], [], [], []))
    for r in cam:
        a = r.get("atlas") or {}
        s0 = {p["true"]: p for p in (a.get("step0") or {}).get("parts", []) if p["shape"] == "bolt"}
        seen = [set(), set(), set()]
        for tn, p in s0.items():
            if p.get("err"):
                sb[(p["kit"], p["pose"])][0].append(p["err"]["along"])
        for x in a.get("relooks", []):
            t = s0.get(x.get("true"))
            if t and x.get("after") and x["true"] not in seen[0]:
                seen[0].add(x["true"])
                sb[(t["kit"], t["pose"])][1].append(x["after"]["along"])
        for x in a.get("phases", []):
            t = s0.get(x.get("true"))
            if not t or "err" not in x:
                continue
            for j, ph in ((1, "close"), (2, "release")):
                if x["phase"] == ph and x["true"] not in seen[j] and (ph != "release" or x.get("held")):
                    seen[j].add(x["true"])
                    sb[(t["kit"], t["pose"])][j + 1].append(x["err"]["along"])

    def sgn(v):
        return f"{_q(v, 50):+.1f} ({100 * sum(1 for x in v if x > 0) / len(v):.0f}%, {len(v)})" if v else "-"
    for k in sorted(sb, key=lambda k: kkey((k[0], k[1], ""))):
        L.append(f"| {k[0]} | {k[1]} | " + " | ".join(sgn(v) for v in sb[k]) + " |")
    L.append("")

    # ---------------- 3. size-class confusion matrix (step 0, and after re-looks)
    L.append("## 3. Size-class confusion at step 0 (true kit -> perceived kit, matched parts)\n")
    conf = defaultdict(Counter)
    for (kit, _pose, _prof), items in parts.items():
        for _, p in items:
            conf[kit]["MISSED" if p.get("missed") else p["kit_perc"]] += 1
    for kit in sorted(conf, key=lambda k: kkey((k, "", ""))):
        c = conf[kit]
        tot = sum(c.values())
        wrong = {k: v for k, v in c.items() if k != kit}
        L.append(f"- {kit} (n={tot}): correct {_pct(c.get(kit, 0), tot)}" + (
            "; " + ", ".join(f"{k} {v}" for k, v in sorted(wrong.items(), key=lambda kv: -kv[1])) if wrong else ""))
    L.append("")
    # resizes by re-looks
    rs, rsk = Counter(), Counter()
    for r in cam:
        a = r.get("atlas") or {}
        s0 = {p["true"]: p for p in (a.get("step0") or {}).get("parts", [])}
        lastk = {}
        for x in a.get("relooks", []):
            if x.get("true") and x.get("kit_perc"):
                lastk[x["true"]] = x["kit_perc"]
        for tn, k in lastk.items():
            p = s0.get(tn, {})
            if p.get("kit_perc") and k != p["kit_perc"]:
                rs["fixed" if k == p["kit"] else ("broke" if p["kit_perc"] == p["kit"] else "changed, still wrong")] += 1
                rsk[(p["kit"], p["pose"], p["kit_perc"], k)] += 1
    if rs:
        L.append(f"Re-look resizes: {dict(rs)} (fixed = wrong at step 0, right after; broke = right at step 0, wrong after). "
                 "Most common (true kit, start pose, step-0 kit -> final kit): " + ", ".join(
                     f"{k[0]}/{k[1]} {k[2]}->{k[3]} {v}" for k, v in rsk.most_common(8)) + "\n")
    pcm = Counter()
    for (kit, pose, _prof), items in parts.items():
        for _, p in items:
            if p.get("pose_perc") and p["pose_perc"] != pose:
                pcm[(kit.split("_")[0], pose, p["pose_perc"])] += 1
    tot = Counter((kit.split("_")[0], pose) for (kit, pose, _), items in parts.items() for _ in items)
    L.append("Pose-class confusion at step 0 (shape, true pose -> perceived pose): " + ", ".join(
        f"{k[0]} {k[1]}->{k[2]} {v}/{tot[(k[0], k[1])]}" for k, v in pcm.most_common(8)) + "\n")

    # ---------------- 4. phantoms
    L.append("## 4. Phantoms (perceived at step 0, no true part of that shape within 6 cm)\n")
    ph = defaultdict(list)
    for r in cam:
        for p in ((r.get("atlas") or {}).get("step0") or {}).get("phantoms", []):
            ph[r["profile"]].append(p)
    for prof in sorted(ph):
        eps = sum(1 for r in cam if r["profile"] == prof)
        c = Counter(f"{p['kit_perc']}/{p['pose_perc']}" for p in ph[prof])
        near = Counter("near a true " + (p["nearest_kit"].split("_")[0] if p["nearest_mm"] < 120 else "nothing (>12 cm)")
                       for p in ph[prof])
        L.append(f"- {prof}: {len(ph[prof])} phantoms in {eps} episodes ({len(ph[prof]) / max(eps, 1):.2f}/ep); "
                 f"by perceived kit/pose: " + ", ".join(f"{k} {v}" for k, v in c.most_common(8)) +
                 f"; {dict(near)}")
    targeted = sum(1 for g in G if g["phantom_target"])
    late = [len({x[1] for x in (r.get("atlas") or {}).get("late_phantoms", [])}) for r in cam]
    L.append(f"\nGoals whose plan targeted a phantom: {targeted}. Names first created at a later tripod refresh that match "
             f"no unclaimed true part (duplicate tracks of a moved/placed part, or phantoms): {sum(late)} unique names, "
             f"{sum(1 for x in late if x)}/{len(late)} episodes have one.\n")

    # ---------------- 5. fixture / seats
    L.append("## 5. Fixture and seat error at step 0 (mm, deg)\n")
    L.append("| profile | n | fixture xy | fixture yaw | " + " | ".join(
        ["tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]) + " |")
    L.append("|---|---|---|---|" + "---|" * 7)
    for prof in ("public", "wide"):
        rr = [((r.get("atlas") or {}).get("step0") or {}) for r in cam if r["profile"] == prof]
        rr = [x for x in rr if x]
        if not rr:
            continue
        cells = [_mp([x["seats"].get(s) for x in rr if x.get("seats", {}).get(s) is not None])
                 for s in ["tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]]
        L.append(f"| {prof} | {len(rr)} | {_mp([x['fixture']['xy'] for x in rr])} | "
                 f"{_mp([x['fixture']['yaw_deg'] for x in rr])} | " + " | ".join(cells) + " |")
    big = [(r["task"], r["seed"], r["profile"], ((r.get("atlas") or {}).get("step0") or {}).get("fixture", {}).get("xy", 0))
           for r in cam]
    nb = sum(1 for b in big if (b[3] or 0) > 5)
    L.append(f"\nEpisodes with fixture xy error > 5 mm: {nb}/{len(big)}.\n")

    # ---------------- 6. re-looks and stale tracks
    L.append("## 6. Wrist re-looks and stale tracks\n")
    rl = defaultdict(lambda: {"n": 0, "fail": 0, "imp": [], "before": [], "after": [], "worse5": 0})
    for r in cam:
        a = r.get("atlas") or {}
        s0 = {p["true"]: p for p in (a.get("step0") or {}).get("parts", [])}
        phs = a.get("phases", [])
        for x in a.get("relooks", []):
            p = s0.get(x.get("true"), {})
            mine = [y for y in phs if y.get("perc") == x["perc"] and y["step"] <= x["step"]]
            ctx = ("after release" if any(y["phase"] == "release" for y in mine) else
                   "after a grasp try" if any(y["phase"] == "close" for y in mine) else "before 1st grasp")
            key = (p.get("kit", x.get("kit_perc")), p.get("pose", "?"), ctx, min(int(x["i"]), 3))
            b = rl[key]
            b["n"] += 1
            if not x["ok"]:
                b["fail"] += 1
            if x.get("before") and x.get("after"):
                b["before"].append(x["before"]["xy"])
                b["after"].append(x["after"]["xy"])
                if x["after"]["xy"] > x["before"]["xy"] + 5:
                    b["worse5"] += 1
    L.append("Context: `before 1st grasp` (hover/follow-up looks that aim the grasp), `after a grasp try` (re-approach "
             "after a missed or dropped grasp), `after release` (verify looks on a placed part). `?` pose = a part first "
             "named after step 0. Errors vs the true part the name was matched to; a huge `before` with `no match` is a "
             "track pointing at the wrong place (stale or swapped).\n")
    L.append("| kit | pose | context | re-look # (3 = 3+) | n | no match | xy before | xy after | made > 5 mm worse |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    cx = {"before 1st grasp": 0, "after a grasp try": 1, "after release": 2}
    for key in sorted(rl, key=lambda k: (kkey((k[0] or "", k[1], "")), cx[k[2]], k[3])):
        b = rl[key]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {b['n']} | {_pct(b['fail'], b['n'])} | {_mp(b['before'])} | "
                 f"{_mp(b['after'])} | {_pct(b['worse5'], len(b['after']))} |")
    chk = sum((r.get("atlas") or {}).get("refresh_checks", 0) for r in cam)
    st = [x for r in cam for x in (r.get("atlas") or {}).get("stale", [])]
    L.append(f"\nStale tracks at tripod refreshes: {len(st)} of {chk} part checks (> {STALE_M * 1000:.0f} mm off); "
             f"episodes with one: {sum(1 for r in cam if (r.get('atlas') or {}).get('stale'))}/{n}. "
             f"Unmet goals whose part had a stale track: {sum(1 for g in G if g['stale'] and not g['met'])}.\n")

    # ---------------- 7. conditional harm of each error condition
    L.append("## 7. How much each error condition costs a goal (goal parts only)\n")
    L.append("P(goal unmet | condition) vs P(goal unmet | not); `excess` = how many unmet goals the condition explains "
             "beyond the base rate.\n")
    conds = {
        "missed at step 0": lambda g: g["missed"],
        "size class wrong at step 0": lambda g: g["size_conf"],
        "size class wrong after re-looks": lambda g: g["size_conf_final"],
        "pose class wrong at step 0": lambda g: g["pose_conf"],
        "step-0 xy > 8 mm": lambda g: g["step0"] is not None and g["step0"]["xy"] > 8,
        "aim error (chain threshold)": lambda g: _aim_bad(g["close"]),
        "aim across-axis/xy > 3 mm": lambda g: g["close"] is not None and _perp(g["close"]) > 3,
        "aim along bolt axis > 10 mm": lambda g: g["close"] is not None and abs(g["close"].get("along", 0)) > 10,
        "aim axis > 20 deg (bolts)": lambda g: g["close"] is not None and 20 < g["close"].get("axis", 0) < 160,
        "head/tip flipped at aim": lambda g: g["close"] is not None and g["close"].get("axis", 0) >= 160,
        "release in-hand xy > 4 mm": lambda g: g["release"] is not None and g["release"]["xy"] > 4,
        "release in-hand xy > 2 mm": lambda g: g["release"] is not None and g["release"]["xy"] > 2,
        "goal seat xy > 4 mm": lambda g: g["seat_err"] is not None and g["seat_err"] > 4,
        "goal seat xy > 2 mm": lambda g: g["seat_err"] is not None and g["seat_err"] > 2,
        "a re-look found nothing": lambda g: g["relook_fail"] > 0,
        "stale track (2-10 cm)": lambda g: 0 < g.get("stale_max_mm", 0) <= 100,
        "track jumped > 10 cm": lambda g: g.get("stale_max_mm", 0) > 100,
        "3+ grasp tries": lambda g: g.get("n_close", 0) >= 3,
        "never grasped (no close phase)": lambda g: g["close"] is None,
    }
    L.append("| condition | goals with it | unmet with | unmet without | excess unmet |")
    L.append("|---|---|---|---|---|")
    rows7 = []
    for name, f in conds.items():
        w = [g for g in G if f(g)]
        wo = [g for g in G if not f(g)]
        uw = sum(not g["met"] for g in w)
        uwo = sum(not g["met"] for g in wo)
        base = uwo / len(wo) if wo else 0.0
        rows7.append((uw - base * len(w), name, len(w), uw, uwo, len(wo)))
    for ex, name, nw, uw, uwo, nwo in sorted(rows7, reverse=True):
        L.append(f"| {name} | {nw} | {_pct(uw, nw)} | {_pct(uwo, nwo)} | {ex:.1f} |")
    L.append("")
    # ---------------- 7b. precision of met goals
    L.append("## 7b. Final placement distance of met goals, camera vs truth run (mm, median / p90)\n")
    L.append("| kit | seat kind | n met (cam) | camera | truth (same jobs, met) | steps cam / truth (median) |")
    L.append("|---|---|---|---|---|---|")
    pd = defaultdict(lambda: ([], [], [], []))
    for r in cam:
        t = tru.get((r["task"], int(r["seed"]), r["profile"]))
        tg = {(g["part"], g["seat"]): g for g in (t or {}).get("goals", [])}
        kits = {g["part"]: g.get("kit", "") for g in r.get("truth_goals") or []}
        for g in r.get("goals", []):
            if not g.get("met"):
                continue
            sk = "tray" if g["seat"] == "tray" else g["seat"].split("_")[0] if not g["seat"].startswith("on:") else "on bolt"
            k = (kits.get(g["part"], "?"), sk)
            pd[k][0].append(1000 * float(g["distance"]))
            tt = tg.get((g["part"], g["seat"]))
            if tt and tt.get("met"):
                pd[k][1].append(1000 * float(tt["distance"]))
            pd[k][2].append(int(r.get("steps") or 0))
            if t:
                pd[k][3].append(int(t.get("steps") or 0))
    for k in sorted(pd, key=lambda k: kkey((k[0], "", ""))):
        c, tt, sc, stt = pd[k]
        L.append(f"| {k[0]} | {k[1]} | {len(c)} | {_mp(c)} | {_mp(tt)} | {_q(sc, 50):.0f} / {_q(stt, 50):.0f} |")
    L.append("")
    # ---------------- 8. per pack
    L.append("## 8. Per pack and profile\n")
    for pack in ("v3", "v4"):
        for prof in ("public", "wide"):
            rr = [r for r in cam if (r["task"].startswith("v4_")) == (pack == "v4") and r["profile"] == prof]
            if not rr:
                continue
            pp = [(r, tru.get((r["task"], int(r["seed"]), r["profile"]))) for r in rr]
            pt = [float(t.get("points") or 0) for _, t in pp if t]
            L.append(f"- {pack} {prof}: n={len(rr)}, camera {np.mean([float(r.get('points') or 0) for r in rr]):.1f} pts "
                     f"({_pct(sum(bool(r.get('success')) for r in rr), len(rr))} success)" +
                     (f", truth {np.mean(pt):.1f} pts (n={len(pt)})" if pt else ""))
    L.append("")
    text = "\n".join(L) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    return text


# ------------------------------------------------------------------ CLI


def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="a few episodes locally (rendering needs MUJOCO_GL=egl or osmesa)")
    r.add_argument("--state", default="perception", choices=["perception", "truth"])
    r.add_argument("--packs", default=",".join(PACKS))
    r.add_argument("--tasks", default="")
    r.add_argument("--seeds", default="1200")
    r.add_argument("--profile", default="split", choices=["split", "swap", "public", "wide"])
    r.add_argument("--limit", type=int, default=4)
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--cam", nargs="+", required=True)
    p.add_argument("--truth", nargs="*", default=[])
    p.add_argument("--note", default="")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "report":
        print(report(a.cam, a.truth, a.out, a.note))
        return
    from eval_fastener import parse_seeds
    os.chdir(ROOT)
    packs = a.packs.split(",")
    jobs = make_jobs(packs, parse_seeds(a.seeds), a.tasks, a.profile)[: a.limit or None]
    init_worker(a.state, packs, WIDE_PROFILE_PACK)
    with open(a.out, "a") as fh:
        for j in jobs:
            row = run_job(j)
            fh.write(json.dumps(row, default=str) + "\n")
            print(f"[atlas] {j} {'OK' if row.get('success') else 'no'} {row.get('points')} {row.get('error', '')}",
                  flush=True)


if __name__ == "__main__":
    _cli()
