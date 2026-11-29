"""Pool-worker entry points for the packed random sweep (tools/sweep_packed.py): eval_teacher_submission.run_one with
the G2 stress diagnostics of tools/modal_stress.py (step-0 / last perception error per true part, planned vs engine
goals as kit ids, violations), and a per-job pack + scene profile, so one warm pool can run several packs and
profiles. Spawn-safe: no Modal import.

    worker_init(packs, cfg, eval_fast)   packs = [pack_dir, ...]; every pack is registered, its profiles/eval.json loaded
    worker_run((pack, profile, task, seed))   profile "wide" = that pack's profiles/eval.json, "public" = public ranges
"""
from __future__ import annotations

import os
import sys

_READY: dict = {"snap": {}, "pol": None}
_PROF: dict = {}
_ARM: dict = {}          # per-job TeacherConfig overrides (paired A/B arms in one pool), applied after the base cfg


def _arm_hook() -> None:
    """Patch TeacherConfig.__init__ once so every new config also takes the current job's arm overrides."""
    import dataclasses
    import ghost.fastener_teacher as ft
    if getattr(ft.TeacherConfig, "_arm_hooked", False):
        return
    orig = ft.TeacherConfig.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        for name, val in _ARM.items():
            setattr(self, name, val)
    ft.TeacherConfig.__init__ = init
    ft.TeacherConfig._arm_hooked = True
    globals()["_KINDS"] = {f.name: type(f.default) for f in dataclasses.fields(ft.TeacherConfig)}


_ENV_ORIG: dict = {}


def _set_arm(text: str) -> None:
    """k=v sets a TeacherConfig field; env.NAME=v sets an environment variable for this job only (restored before the
    next), e.g. env.RC_DETECTOR_PATH=/weights/perception/detector_b.pt for a paired detector A/B."""
    _ARM.clear()
    for name, val in _ENV_ORIG.items():
        if val is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = val
    for kv in (text or "").split(","):
        if not kv:
            continue
        k, v = kv.split("=", 1)
        if k.startswith("env."):
            _ENV_ORIG.setdefault(k[4:], os.environ.get(k[4:]))
            os.environ[k[4:]] = v
            continue
        t = _KINDS[k]
        _ARM[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)


def _M():
    import eval_teacher_submission as m
    return m


def _part_errors(cell, state) -> dict:
    """Per true part: the policy's estimate of it (same kit nearest, else same shape nearest) vs truth, now."""
    import numpy as np
    from ghost.fastener_state import PartState
    env = cell.env
    try:        # the policy's state is in the observation frame: world minus the base_link position
        base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
    except (KeyError, AttributeError):
        base = np.zeros(3)
    est = list((getattr(state, "parts", None) or {}).values())
    used, rows = set(), {}
    for n in env.part_body:
        kit = env._parts[n].part.part_id
        tp, tR = env.part_pose(n)
        tp, tR = np.asarray(tp, float) - base, np.asarray(tR, float)
        try:
            tcls = PartState(n, kit, tp, tR).cls()
        except Exception:  # noqa: BLE001
            tcls = "?"
        shape = kit.split("_")[0]
        cands = [p for p in est if id(p) not in used and p.kit_id == kit] or \
                [p for p in est if id(p) not in used and p.kit_id.split("_")[0] == shape]
        best = min(cands, key=lambda p: float(np.linalg.norm(np.asarray(p.pos)[:2] - tp[:2])), default=None)
        if best is None or float(np.linalg.norm(np.asarray(best.pos)[:2] - tp[:2])) > 0.06:
            rows[n] = {"kit": kit, "cls": tcls, "missed": True}
            continue
        used.add(id(best))
        d = np.asarray(best.pos, float) - tp
        rows[n] = {"kit": kit, "cls": tcls, "est_kit": best.kit_id, "est_cls": best.cls(),
                   "xy_mm": round(float(np.linalg.norm(d[:2])) * 1000, 1), "z_mm": round(float(d[2]) * 1000, 1)}
    phantoms = [p.kit_id for p in est if id(p) not in used]
    return {"parts": rows, "phantoms": phantoms}


def _hook(m) -> None:
    """Wrap TeacherPolicy.act to snapshot the first and the latest perception error (once per container)."""
    from policy.teacher import TeacherPolicy
    if getattr(TeacherPolicy, "_g2_hooked", False):
        return
    orig = TeacherPolicy.act

    def act(self, obs):
        out = orig(self, obs)
        _READY["pol"] = self
        try:
            if self.state is not None:
                snap = _part_errors(_M()._W["cell"], self.state)
                snap["step"] = int(_M()._W["cell"].env.step_count)
                if "first" not in _READY["snap"]:
                    _READY["snap"]["first"] = snap
                _READY["snap"]["last"] = snap
        except Exception as exc:  # noqa: BLE001
            _READY["snap"]["error"] = repr(exc)
        return out

    TeacherPolicy.act = act
    TeacherPolicy._g2_hooked = True


def worker_init(packs: list, cfg: str = "", eval_fast: bool = False) -> None:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import eval_fast as ef
    ef._paths()
    m = _M()
    m._init("perception", packs[0], True, "official", True, cfg)
    from rc_engine.tasks import variation
    from tools.fastener_pack import register_pack
    for p in packs:
        if not p:                 # "" = the engine's own public tasks (bolt_and_nut_to_fixture, ...)
            continue
        register_pack(p)
        _PROF[p] = variation.load_eval_profile(p)
    _hook(m)
    _arm_hook()
    if os.environ.get("RC_ONPOLICY_DET"):       # on-policy detector frames (tools/onpolicy_det.py)
        import onpolicy_det
        onpolicy_det.install(m, os.environ["RC_ONPOLICY_DET"],
                             os.environ.get("RC_DET_CLASSES", "/weights/perception/classes.json"))
    if eval_fast:
        ef.install_lazy_envelope()
    ef._INFO["eval_fast"] = bool(eval_fast)


def worker_run(job) -> dict:
    import eval_fast as ef
    from rc_engine.tasks import variation
    m = _M()
    pack, profile, task, seed = job[:4]
    arm = job[4] if len(job) > 4 else ""
    _set_arm(arm.split(":", 1)[1] if ":" in arm else "")
    if profile == "wide":
        if _PROF.get(pack) is None:
            return {"task": task, "seed": seed, "pack": pack, "profile": profile, "points": 0.0, "success": False,
                    "steps": 0, "error": f"no profiles/eval.json in {pack}"}
        variation._EVAL = _PROF[pack]
        m._W["profile"] = "eval"
    else:
        m._W["profile"] = "public"
    m._W["perturb"] = {}
    if os.environ.get("RC_ONPOLICY_DET"):
        import onpolicy_det
        onpolicy_det.begin(task, seed)
    _READY["snap"], _READY["pol"] = {}, None
    r = m.run_one((task, seed, False))
    try:
        ev = m._W["cell"].evaluation()
        r.update(violations=list(ev.violations), decoys_clear=bool(ev.decoys_clear), order_ok=bool(ev.order_ok),
                 counted=int(ev.counted))
    except Exception as exc:  # noqa: BLE001
        r["eval_error"] = repr(exc)
    try:
        pol = _READY.get("pol")
        parts = pol.state.parts if pol is not None and pol.state is not None else {}
        kit = lambda n: parts[n].kit_id if n in parts else n  # noqa: E731
        r["planned_kits"] = [(kit(g.part), g.seat, kit(g.on) if g.on else None)
                             for g in (getattr(pol.state, "goals", None) or pol._goals or [])]
        r["truth_kits"] = [(k, s, m._W["cell"].env._parts[o].part.part_id if o else None)
                           for _, k, s, o in r.get("truth_goals", [])]
    except Exception as exc:  # noqa: BLE001
        r["plan_error"] = repr(exc)
    r["percep"] = _READY["snap"].get("first")
    r["percep_last"] = _READY["snap"].get("last")
    r["percep_error"] = _READY["snap"].get("error")
    r["perturb"] = ""
    r["state"] = "perception"
    r["pack"], r["profile"] = pack, profile
    r["arm"] = arm.split(":", 1)[0] if arm else ""
    try:
        r["state_hash"] = ef.state_hash(m._W["cell"])
    except Exception as exc:  # noqa: BLE001
        r["state_hash"] = f"err {type(exc).__name__}"
    r["eval_fast"] = bool(ef._INFO["eval_fast"])
    r["deterministic"] = os.environ.get("RC_DETERMINISTIC") == "1"
    r["pid"] = os.getpid()
    return r
