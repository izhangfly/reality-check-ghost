"""Eval-only diagnostics for the placement-precision census (#120): the profile the engine actually drew at reset,
and the engine's own goal measurements (plus a bolt's tip / bearing-face offsets off the hole axis separately)
snapshotted when the teacher enters a probe or a release phase and when it leaves a release phase."""
from __future__ import annotations

import math

_D: dict = {}


def _goal_snap(env) -> list:
    import numpy as np
    out = []
    for g in env.task.goals:
        try:
            ms = env.goal_measures(g)
        except Exception:  # noqa: BLE001
            ms = None
        row = {"part": g.part, "kit": env._parts[g.part].part.part_id,
               "m": None if ms is None else {m.label.split(" ", 1)[1]: round(1000 * m.err, 2) if m.tol < 0.1
                                              else round(math.degrees(m.err), 2) for m in ms}}
        seat = env.seats.get(g.seat) if g.seat else None
        if seat is not None and seat.kind == "hole_vertical" and env._parts[g.part].part.shape == "bolt":
            pts = env.bolt_points(g.part)
            c = np.array(seat.xy)
            row["tip_xy"] = [round(1000 * float(v), 2) for v in pts["tip"][:2] - c]
            row["uh_xy"] = [round(1000 * float(v), 2) for v in pts["under_head"][:2] - c]
            row["uh_dz"] = round(1000 * float(pts["under_head"][2] - (seat.top_z - env.head_sink(env._parts[g.part].part, seat))), 2)
        elif seat is not None and seat.kind != "tray":
            pos, _ = env.part_pose(g.part)
            row["c_xy"] = [round(1000 * float(v), 2) for v in np.asarray(pos[:2]) - np.array(seat.xy)]
        out.append(row)
    return out


def reset() -> None:
    _D.clear()
    _D["snaps"] = []


def install() -> None:
    import eval_teacher_submission as m
    import ghost.fastener_teacher as ft
    from rc_engine.tasks import tabletop as tt
    if getattr(ft.Teacher, "_placeq_hooked", False):
        return
    orig_draw = tt.TabletopEnv._draw_episode

    def draw(self, seed, profile, *a, **k):
        _D["profile_played"] = getattr(profile, "name", str(profile))
        return orig_draw(self, seed, profile, *a, **k)
    tt.TabletopEnv._draw_episode = draw
    orig_sp = ft.Teacher._set_phase

    def sp(self, name):
        prev = self.phase or ""
        try:
            if name.startswith(("probe:", "release:")) or prev.startswith("release:"):
                lab = name if not prev.startswith("release:") else f"after_{prev}"
                env = m._W["cell"].env
                snap = {"step": int(self.step), "at": lab, "goals": _goal_snap(env)}
                if name.startswith("release:"):
                    import numpy as np
                    ps, Rs = self.site_cmd()
                    pl, _Rl = self.r.site_live()
                    snap["Rs"] = np.round(np.asarray(Rs, float), 4).tolist()
                    snap["live_minus_cmd_mm"] = np.round(1000 * (np.asarray(pl) - np.asarray(ps)), 2).tolist()
                    snap["grasp_kind"] = getattr(self, "grasp_kind", "")
                _D.setdefault("snaps", []).append(snap)
        except Exception as exc:  # noqa: BLE001
            _D["snap_error"] = repr(exc)
        orig_sp(self, name)
    ft.Teacher._set_phase = sp
    orig_move = ft.Teacher.move

    def move(self, *a, **k):
        try:
            if (self.phase or "").startswith("release:") and not getattr(self, "_pq_open_snapped", "") == self.phase:
                self._pq_open_snapped = self.phase
                env = m._W["cell"].env
                _D.setdefault("snaps", []).append({"step": int(self.step), "at": "opened_" + self.phase,
                                                    "goals": _goal_snap(env)})
        except Exception as exc:  # noqa: BLE001
            _D["snap_error"] = repr(exc)
        return orig_move(self, *a, **k)
    ft.Teacher.move = move
    orig_grip = ft.Teacher.gripper

    def gripper(self, g, *a, **k):
        try:
            if (self.phase or "").startswith("release:"):
                env = m._W["cell"].env
                _D.setdefault("snaps", []).append({"step": int(self.step), "at": f"grip{g:.2f}_" + self.phase,
                                                    "goals": _goal_snap(env)})
        except Exception as exc:  # noqa: BLE001
            _D["snap_error"] = repr(exc)
        return orig_grip(self, g, *a, **k)
    ft.Teacher.gripper = gripper
    ft.Teacher._placeq_hooked = True


def collect(env) -> dict:
    out = {"profile_played": _D.get("profile_played"), "snaps": list(_D.get("snaps", []))[-24:]}
    try:
        out["final"] = _goal_snap(env)
    except Exception as exc:  # noqa: BLE001
        out["final_error"] = repr(exc)
    if "snap_error" in _D:
        out["snap_error"] = _D["snap_error"]
    return out
