"""Measurement-only probe (never shipped): per-/act phase timing, a stack sampler for slow calls, and a per-episode
record (teacher events, plan, compute-guard flags) written to /scratch for the replica to collect after each rep."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import Counter

SCR = os.environ.get("RC_SCRATCH") or ("/scratch" if os.access("/scratch", os.W_OK) else "/tmp")
SLOW_S = 0.4
_cur = {"tid": None, "t0": None, "phases": None, "samples": None}
_lock = threading.Lock()


def _jw(path, obj, mode="a"):
    try:
        if mode == "w":
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(obj, f, default=str)
            os.replace(tmp, path)
        else:
            with open(path, "a") as f:
                f.write(json.dumps(obj, default=str) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _frame_key(fr):
    out, inner = [], None
    while fr is not None:
        fn = fr.f_code.co_filename
        if inner is None:
            inner = "/".join(fn.split("/")[-2:]) + ":" + fr.f_code.co_name
        if ("/submission" in fn or "/ghost/" in fn or "/policy/" in fn) and "_cg_probe" not in fn:
            out.append(f"{fn.split('/')[-1]}:{fr.f_code.co_name}:{fr.f_lineno}")
            if len(out) >= 4:
                break
        fr = fr.f_back
    return " < ".join(out) + f" || {inner}"


def _sampler():
    while True:
        time.sleep(0.05)
        try:
            tid, t0 = _cur["tid"], _cur["t0"]
            if tid is None or t0 is None or time.perf_counter() - t0 < 0.3:
                continue
            fr = sys._current_frames().get(tid)
            if fr is not None and _cur["samples"] is not None:
                _cur["samples"][_frame_key(fr)] += 1
        except Exception:  # noqa: BLE001
            pass


def _timed(owner, attr, label):
    fn = getattr(owner, attr, None)
    if fn is None or getattr(fn, "_cg_wrapped", False):
        return

    def w(*a, **kw):
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            ph = _cur["phases"]
            if ph is not None:
                ph[label] = ph.get(label, 0.0) + time.perf_counter() - t
                ph[label + "#n"] = ph.get(label + "#n", 0) + 1
    w._cg_wrapped = True
    setattr(owner, attr, w)


_gil = {"call_max": 0.0, "idle_max": 0.0, "n01": 0, "n1": 0}
_gc = {"t": None, "max": 0.0, "n2": 0, "tot": 0.0}
_tl = threading.local()
_acc = {"last": None}


def _gil_mon():
    while True:
        t = time.perf_counter()
        time.sleep(0.002)
        gap = time.perf_counter() - t - 0.002
        if _cur["tid"] is not None:
            _gil["call_max"] = max(_gil["call_max"], gap)
        else:
            _gil["idle_max"] = max(_gil["idle_max"], gap)
        _gil["n01"] += gap > 0.1
        _gil["n1"] += gap > 1.0


def _gc_cb(phase, info):
    if phase == "start":
        _gc["t"] = time.perf_counter()
    elif _gc["t"] is not None:
        d = time.perf_counter() - _gc["t"]
        _gc["max"] = max(_gc["max"], d)
        _gc["tot"] += d
        _gc["n2"] += info.get("generation") == 2


def _patch_server():
    try:
        srv = sys.modules.get("rc_runtime.server")
        S = getattr(srv, "RuntimeServer", None)
        if S is None:
            return "no rc_runtime.server"
        prt, pr = S.process_request_thread, S.process_request

        def process_request(self, request, client_address):
            _acc["last"] = time.perf_counter()
            return pr(self, request, client_address)

        def process_request_thread(self, request, client_address):
            _tl.t_thread = time.perf_counter()
            _tl.t_acc = _acc["last"]
            return prt(self, request, client_address)
        S.process_request, S.process_request_thread = process_request, process_request_thread
        return "ok"
    except Exception as e:  # noqa: BLE001
        return repr(e)


def _threads():
    try:
        return int(open("/proc/self/status").read().split("Threads:")[1].split()[0])
    except Exception:  # noqa: BLE001
        return None


def install(cls):
    import gc
    orig_act, orig_load = cls.act, cls.load
    threading.Thread(target=_sampler, daemon=True, name="cg-sampler").start()
    threading.Thread(target=_gil_mon, daemon=True, name="cg-gil").start()
    gc.callbacks.append(_gc_cb)
    _srv_patch = _patch_server()
    ep = {"id": None}

    def load(self):
        orig_load(self)
        try:
            P = self._perception
            E = getattr(P, "Estimator", None)
            if E is not None:
                for a, l in (("_full", "full_look"), ("_wrist_relook", "wrist_relook"), ("_plan", "est_plan"),
                             ("update", "est_update")):
                    _timed(E, a, l)
            est = getattr(P, "_EST", None)
            if est is not None:
                _timed(est.V, "estimate_scene", "estimate_scene")
                for name in dir(est.D):
                    if name.startswith(("detect", "run_detector", "estimate_scene_from_detector", "_infer", "infer")):
                        if callable(getattr(est.D, name)):
                            _timed(est.D, name, "det:" + name)
                if hasattr(est.V, "self_calibrate"):
                    _timed(est.V, "self_calibrate", "selfcal")
            from ghost import controller as C
            _timed(C.TeacherController, "step", "ctrl_step")
            _timed(cls, "_plan", "wrap_plan")
            if getattr(self, "_make_controller", None) is not None:
                mk = self._make_controller

                def mk2(*a, **kw):
                    ep["ctrl_starts"] = ep.get("ctrl_starts", 0) + 1
                    t = time.perf_counter()
                    try:
                        return mk(*a, **kw)
                    finally:
                        ph = _cur["phases"]
                        if ph is not None:
                            ph["make_ctrl"] = ph.get("make_ctrl", 0.0) + time.perf_counter() - t
                self._make_controller = mk2
        except Exception as exc:  # noqa: BLE001
            print(f"[cg-probe] patch failed: {exc!r}", flush=True)

    def act(self, obs):
        e = obs.get("episode_id") if isinstance(obs, dict) else None
        step = obs.get("step", 0) if isinstance(obs, dict) else -1
        if e != ep["id"]:
            ep.clear()
            ep.update({"id": e, "calls": 0, "compute": 0.0, "max_s": 0.0, "max_step": None, "n_slow1": 0,
                       "n_slow04": 0, "phase_tot": {}, "slow": [], "ctrl_starts": 0, "t_first": time.time()})
        ph, samples = {}, Counter()
        t_in = time.perf_counter()
        pre = (t_in - getattr(_tl, "t_thread", t_in)) if getattr(_tl, "t_thread", None) else None
        pre_acc = (t_in - _tl.t_acc) if getattr(_tl, "t_acc", None) else None
        _tl.t_thread = _tl.t_acc = None
        if e == ep.get("id") and pre is not None:
            ep["pre_max"] = max(ep.get("pre_max", 0.0), pre)
            ep["pre_acc_max"] = max(ep.get("pre_acc_max", 0.0), pre_acc or 0.0)
            ep["pre_n05"] = ep.get("pre_n05", 0) + (pre > 0.5)
        ep["srv_patch"] = _srv_patch
        _gil["call_max"] = 0.0
        with _lock:
            _cur.update({"tid": threading.get_ident(), "t0": time.perf_counter(), "phases": ph, "samples": samples})
        t0 = _cur["t0"]
        try:
            return orig_act(self, obs)
        finally:
            dt = time.perf_counter() - t0
            with _lock:
                _cur.update({"tid": None, "t0": None, "phases": None, "samples": None})
            ep["calls"] += 1
            ep["compute"] += dt
            for k, v in ph.items():
                ep["phase_tot"][k] = ep["phase_tot"].get(k, 0) + v
            ep["gil_call_max"] = max(ep.get("gil_call_max", 0.0), _gil["call_max"])
            ep["gil_idle_max"] = max(ep.get("gil_idle_max", 0.0), _gil["idle_max"])
            _gil["idle_max"] = 0.0
            ep["gil_n01"], ep["gil_n1"] = _gil["n01"], _gil["n1"]
            ep["gc_max"], ep["gc_n2"], ep["gc_tot"] = _gc["max"], _gc["n2"], _gc["tot"]
            if dt > 1.0:
                th = _threads()
                ep["threads_slow_max"] = max(ep.get("threads_slow_max", 0), th or 0)
            if dt > ep["max_s"]:
                ep["max_s"], ep["max_step"], ep["max_phases"] = dt, step, {k: round(v, 3) for k, v in ph.items()}
                ep["max_stacks"] = samples.most_common(6)
            if step % 50 == 0:
                try:
                    th = _threads() or 0
                    ep["threads_max"] = max(ep.get("threads_max", 0), th)
                    ep["thread_names"] = dict(Counter(t.name.split("-")[0] for t in threading.enumerate()))
                    ep["py_threads"] = threading.active_count()
                    ep["cpu_count"] = os.cpu_count()
                    ep["affinity"] = len(os.sched_getaffinity(0))
                    tm = sys.modules.get("torch")
                    ep["torch_threads"] = tm.get_num_threads() if tm else None
                except Exception:  # noqa: BLE001
                    pass
            ep["n_slow1"] += dt > 1.0
            ep["n_slow04"] += dt > SLOW_S
            if dt > SLOW_S and len(ep["slow"]) < 40:
                ep["slow"].append({"step": step, "s": round(dt, 3), "ph": {k: round(v, 3) for k, v in ph.items()},
                                   "stacks": samples.most_common(4)})
            if dt > SLOW_S or step % 5 == 0 or step < 3:
                try:
                    t = getattr(getattr(self, "ctrl", None), "teacher", None)
                    st = getattr(self, "state", None)
                    rec = dict(ep)
                    rec.update({
                        "last_step": step, "lean": bool(getattr(self, "lean", False)),
                        "ep_compute_wrapper": getattr(self, "ep_compute", None),
                        "errors": getattr(self, "errors", None),
                        "goals": [(g.part, g.seat, getattr(g, "on", "")) for g in (getattr(st, "goals", None) or [])],
                        "ordered": bool(getattr(st, "ordered", False)),
                        "plan_notes": list(getattr(self, "plan_notes", []) or [])[:20],
                        "events": list(getattr(getattr(t, "trace", None), "events", []) or [])[-120:],
                        "touch_log": list(getattr(t, "touch_log", []) or [])[-20:],
                        "touch_kit": dict(getattr(t, "touch_kit", {}) or {}),
                        "phase": getattr(t, "phase", None) or getattr(t, "_phase", None),
                        "parts": {k: getattr(v, "kit_id", None) for k, v in (getattr(st, "parts", {}) or {}).items()},
                    })
                    _jw(f"{SCR}/cg_cur.json", rec, "w")
                except Exception as exc:  # noqa: BLE001
                    _jw(f"{SCR}/cg_err.jsonl", {"err": repr(exc)})

    cls.act, cls.load = act, load
