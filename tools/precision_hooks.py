"""Eval-only truth logger for RC_PRECISION (placement quality on successful reps).

At every release the teacher's in-hand estimate of the held part (part_from_site(site_live)) is compared with the
simulator's true pose, in the world and the site (tool) frame. At the end, each goal part's true final offset from
its target (hole/pocket axis, bolt bearing face) is logged in world and tool frame (tool = the site rotation at
that part's last release). Installed by tools/precision_measure_modal.py; never imported by the policy."""
from __future__ import annotations

import numpy as np

_D: dict = {}


def reset() -> None:
    _D.clear()
    _D["rel"] = []


def _r(v, k=1000.0):
    return [round(k * float(x), 2) for x in np.asarray(v, float).ravel()]


def _env_name(env, kit: str, p_est):
    best, bd = None, 1e9
    for n, tp in env._parts.items():
        if tp.part.part_id != kit:
            continue
        pos, _ = env.part_pose(n)
        d = float(np.linalg.norm(np.asarray(pos)[:3] - np.asarray(p_est)[:3]))
        if d < bd:
            best, bd = n, d
    return best, bd


def install() -> None:
    import eval_teacher_submission as m
    import ghost.fastener_teacher as ft
    if getattr(ft.Teacher, "_prec_hooked", False):
        return
    orig_sp = ft.Teacher._set_phase

    def sp(self, name):
        try:
            if name.startswith("release:") and self.held and self.T_sp is not None and self.held in self.s.parts:
                env = m._W["cell"].env
                ps, Rs = self.r.site_live()
                pe, Re = self.part_from_site(ps, Rs)
                kit = self.s.parts[self.held].kit.kit_id
                en, dist = _env_name(env, kit, pe)
                row = {"step": int(self.step), "name": self.held, "kit": kit, "env": en,
                       "match_mm": round(1000 * dist, 1), "grasp_kind": getattr(self, "grasp_kind", ""),
                       "Rs": np.round(np.asarray(Rs, float), 4).tolist(), "tp_mm": _r(self.T_sp[0])}
                if en is not None:
                    pt, Rt = env.part_pose(en)
                    d = np.asarray(pt, float) - np.asarray(pe, float)
                    row["inhand_w_mm"] = _r(d)
                    row["inhand_t_mm"] = _r(np.asarray(Rs).T @ d)
                    if env._parts[en].part.shape == "bolt":
                        pts = env.bolt_points(en)
                        row["uh_w_mm"] = _r(pts["under_head"])
                _D["rel"].append(row)
        except Exception as exc:  # noqa: BLE001
            _D["err"] = repr(exc)
        orig_sp(self, name)
    ft.Teacher._set_phase = sp
    from rc_engine.tasks import tabletop as tt
    orig_step = tt.TabletopEnv.step

    def step(self, *a, **k):
        res = orig_step(self, *a, **k)
        try:
            ev = self.last_eval
            if ev is not None and (self.hold > 0 or ev.success_now):
                gs = []
                for g in ev.goals:
                    ms = self.goal_measures(g.goal) or []
                    b = self.part_body[g.goal.part]
                    gs.append({"part": g.goal.part, "rel": bool(g.released), "rest": bool(g.at_rest),
                               "v": round(float(np.linalg.norm(self.data.cvel[b][3:])), 4),
                               "q": round(float(g.quality), 3), "lim": g.quality_limit,
                               "m": {x.label: round(1000 * x.err, 2) if x.tol < 0.1 else round(float(x.err), 4)
                                     for x in ms}})
                _D.setdefault("hold", []).append({"step": int(self.step_count), "hold": int(self.hold),
                                                  "q": round(float(ev.quality), 3), "g": gs})
                _D["hold"] = _D["hold"][-14:]
        except Exception as exc:  # noqa: BLE001
            _D["err"] = repr(exc)
        return res
    tt.TabletopEnv.step = step
    ft.Teacher._prec_hooked = True


def final(env) -> list:
    out = []
    last_R = {}
    for r in _D.get("rel", []):
        if r.get("env"):
            last_R[r["env"]] = np.asarray(r["Rs"], float)
    for g in env.task.goals:
        part = env._parts[g.part].part
        row = {"part": g.part, "kit": part.part_id, "shape": part.shape, "seat": g.seat, "on": g.on}
        try:
            ms = env.goal_measures(g)
            row["m"] = None if ms is None else {x.label: [round(1000 * x.err, 2), round(1000 * x.tol, 2)]
                                                 if x.tol < 0.1 else [round(float(x.err), 4), round(float(x.tol), 4)]
                                                 for x in ms}
        except Exception as exc:  # noqa: BLE001
            row["m_err"] = repr(exc)
        seat = env.seats.get(g.seat) if g.seat else None
        pos, _rot = env.part_pose(g.part)
        pos = np.asarray(pos, float)
        R = last_R.get(g.part)
        vecs = {}
        try:
            if seat is not None and seat.kind == "hole_vertical" and part.shape == "bolt":
                pts = env.bolt_points(g.part)
                c = np.array(seat.xy, float)
                if g.on:
                    wp, _ = env.part_pose(g.on)
                    rest = float(wp[2]) + 0.5 * env._parts[g.on].part.thickness
                else:
                    rest = seat.top_z - env.head_sink(part, seat)
                vecs["tip"] = np.r_[pts["tip"][:2] - c, 0.0]
                vecs["uh"] = np.r_[pts["under_head"][:2] - c, float(pts["under_head"][2]) - rest]
                row["type"] = "bolt_through_washer" if g.on else "bolt_hole"
                if g.on:
                    vecs["washer"] = np.r_[np.asarray(wp)[:2] - c, float(wp[2]) - seat.top_z
                                           - 0.5 * env._parts[g.on].part.thickness]
            elif seat is not None and seat.kind == "hole_vertical" and part.shape == "washer":
                vecs["c"] = np.r_[pos[:2] - np.array(seat.xy), pos[2] - seat.top_z - 0.5 * part.thickness]
                row["type"] = "washer_hole"
            elif seat is not None and seat.kind not in ("tray", "hole_vertical"):
                vecs["c"] = np.r_[pos[:2] - np.array(seat.xy), pos[2] - seat.floor_z - 0.5 * part.thickness]
                row["type"] = f"{part.shape}_pocket"
            elif seat is None and g.on:
                under = env.bolt_points(g.on)["under_head"]
                vecs["c"] = np.r_[pos[:2] - under[:2], pos[2] - 0.5 * part.thickness - float(under[2])]
                row["type"] = f"{part.shape}_on_bolt"
            else:
                row["type"] = "tray" if seat is not None else "other"
        except Exception as exc:  # noqa: BLE001
            row["v_err"] = repr(exc)
        for k, v in vecs.items():
            row[f"{k}_w_mm"] = _r(v)
            if R is not None:
                row[f"{k}_t_mm"] = _r(R.T @ v)
        if R is not None:
            row["Rs"] = np.round(R, 4).tolist()
        out.append(row)
    return out


def collect(env) -> dict:
    out = {"rel": list(_D.get("rel", [])), "hold": list(_D.get("hold", []))}
    try:
        out["final"] = final(env)
    except Exception as exc:  # noqa: BLE001
        out["final_err"] = repr(exc)
    if "err" in _D:
        out["err"] = _D["err"]
    return out
