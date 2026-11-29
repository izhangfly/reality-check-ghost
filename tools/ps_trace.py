"""Precision / speed trace of one episode (hook for tools/eval_teacher_submission.run_one, RC_PS_TRACE=1).

Read-only: it never calls anything with side effects on the teacher or the simulator (no `Teacher.pose`, no
`evaluate()`), so rows are identical with and without it. It records, per episode:

SPEED (every step, compact ints)
  ph    phase id (index into phase_names; the teacher's own phase string, e.g. "carry:washer_m16_0")
  dq    max |joint delta| sent this step, 1e-4 rad
  lag   max |commanded target before this step - live joints|, 1e-4 rad ("the arm has not caught up")
  lagmm flange distance between FK(commanded target before the step) and FK(live joints), 0.01 mm
  vcm   commanded flange speed of this step, mm/s
  g     gripper command x 100
  qmin  the engine's Q of the state at the start of each step, x1000 (min over every goal's toleranced measures);
        qlab = index into qlab_names of the limiting measure. The judged Q = min of qmin over the last ~7 steps (the hold).
  hints (step, event, part) the teacher sent to perception (hover / verify / place_pre / released ...)
  events the teacher's full event log (loops: round N, re-open, stalled, grasp missed ...)

PRECISION (per release of a held part into a goal; `releases`)
  at t_r (just before the pads open), after the pads opened and held, and at the episode end:
  the true part pose, the engine's own goal measures (err, tol, q) of the goal the part belongs to, the commanded
  and live flange pose and joints (and trajectories from PRE steps before to POST steps after the release),
  in-hand offset (true part pose in the site frame vs the teacher's T_sp), the seat the teacher aimed at vs the
  true seat, and the grasp-time perception error (`perc`).

Frames: observation frame = world minus base_link (the policy's frame); all lengths here in mm unless named.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

PRE = 16          # steps before a release kept as a trajectory window
POST = 40         # ... and after


def _fk():
    from ghost.kin import forward_kinematics
    return forward_kinematics


def _mm(v) -> list:
    return [round(float(x) * 1000.0, 2) for x in np.asarray(v, float).reshape(-1)]


def round_list(a) -> list:
    return [round(float(x), 5) for x in np.asarray(a, float).reshape(-1)]


def _yaw(R) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def _ang(Ra, Rb) -> float:
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class PSTrace:
    def __init__(self, cell, pol, task: str, seed: int) -> None:
        self.cell, self.pol = cell, pol
        self.task, self.seed = task, seed
        env = cell.env
        try:
            self.base = np.asarray(env.data.xpos[env.model.body("base_link").id], float)
        except Exception:  # noqa: BLE001
            self.base = np.zeros(3)
        self.fk = _fk()
        self.names: list[str] = []
        self.nid: dict[str, int] = {}
        self.ph, self.dq, self.lag, self.lagmm, self.vcm, self.g = [], [], [], [], [], []
        self.q_cmd_prev = None
        self.p_cmd_prev = None
        self.R_cmd_prev = None
        self.hist: deque = deque(maxlen=PRE)
        self.releases: list[dict] = []
        self.perc: list[dict] = []
        self.grasps: list[dict] = []
        self.events: list[str] = []
        self._tid = None
        self._ne = 0
        self.hints: list = []
        self._hid = None
        self._nh = 0
        self.last_phase = None
        self.true_held: dict[str, str] = {}          # teacher part name -> env part name
        self.open_rel: dict | None = None
        self.active: list[dict] = []                 # releases still collecting their POST window
        self.err = None
        self.goals = list(getattr(env.task, "goals", []) or [])
        self.qmin: list[int] = []            # per step (state at the start of the step): min engine measure quality x1000
        self.qlab: list[int] = []            # ... and the id (into qlab_names) of the limiting measure
        self.qlab_names: list[str] = []
        try:
            from rc_engine.score import measurement_quality
            self._mq = measurement_quality
        except Exception:  # noqa: BLE001
            self._mq = None

    # ------------------------------------------------------------------ helpers
    def _pid(self, name: str) -> int:
        i = self.nid.get(name)
        if i is None:
            i = self.nid[name] = len(self.names)
            self.names.append(name)
        return i

    def _true(self, n: str):
        p, R = self.cell.env.part_pose(n)
        return np.asarray(p, float) - self.base, np.asarray(R, float)

    def _true_for(self, t, name: str, ps) -> str | None:
        """The env part the teacher calls `name`: same kit, nearest the palm."""
        env = self.cell.env
        kit = t.s.parts[name].kit_id if name in t.s.parts else None
        best, bd = None, 1e9
        for n in env.part_body:
            if kit is not None and env._parts[n].part.part_id != kit:
                continue
            p, _ = self._true(n)
            d = float(np.linalg.norm(p - ps))
            if d < bd:
                best, bd = n, d
        return best

    def _goal_for(self, true_name: str):
        for g in self.goals:
            if g.part == true_name or (g.on and g.on == true_name):
                return g
        return None

    def _measures(self, goal) -> list | None:
        if goal is None:
            return None
        try:
            from rc_engine.score import measurement_quality
            ms = self.cell.env.goal_measures(goal)
        except Exception as exc:  # noqa: BLE001
            return [{"error": repr(exc)}]
        if ms is None:
            return None            # engine: a test without tolerance fails (wrong shape, out of the tray, base moved)
        out = []
        for m in ms:
            deg = m.tol >= 0.1
            out.append({"label": m.label, "err": round(float(m.err), 5) if deg else round(1000 * float(m.err), 3),
                        "tol": round(float(m.tol), 5) if deg else round(1000 * float(m.tol), 3),
                        "unit": "rad" if deg else "mm", "q": round(float(measurement_quality(m.err, m.tol)), 3)})
        return out

    def _qnow(self) -> tuple[float, str]:
        """Engine Q of the state right now: min over every goal's toleranced measures (the judged Q is the minimum of
        this over the samples of the success hold)."""
        env = self.cell.env
        best, lab = 1.0, ""
        if self._mq is None:
            return best, lab
        for g in self.goals:
            try:
                ms = env.goal_measures(g)
            except Exception:  # noqa: BLE001
                continue
            if ms is None:
                if best > 0.0:
                    best, lab = 0.0, f"{g.part} untoleranced"
                continue
            for m in ms:
                q = self._mq(m.err, m.tol)
                if q < best:
                    best, lab = q, m.label
        return best, lab

    def _site_cmd(self, q):
        r = self.fk(np.asarray(q, float))
        return np.asarray(r.ee_pos, float), np.asarray(r.ee_rot, float)

    # ------------------------------------------------------------------ perception error before a grasp
    def _perc(self, t, phase: str, step: int) -> None:
        kind, _, name = phase.partition(":")
        p = t.s.parts.get(name)
        if p is None:
            return
        env = self.cell.env
        cands = [n for n in env.part_body if env._parts[n].part.part_id == p.kit_id]
        if not cands:
            self.perc.append({"step": step, "phase": kind, "kit": p.kit_id, "wrong_kit": True})
            return
        best = min(cands, key=lambda n: float(np.linalg.norm(self._true(n)[0] - np.asarray(p.pos, float))))
        tp, tR = self._true(best)
        d = np.asarray(p.pos, float) - tp
        e = {"step": step, "phase": kind, "kit": p.kit_id, "cls": p.cls(), "true_part": best,
             "xy_mm": round(float(np.linalg.norm(d[:2])) * 1000, 2), "z_mm": round(float(d[2]) * 1000, 2),
             "dx_mm": round(float(d[0]) * 1000, 2), "dy_mm": round(float(d[1]) * 1000, 2),
             "conf": round(float(getattr(p, "confidence", 0.0) or 0.0), 2)}
        if p.shape == "bolt":
            e["along_mm"] = round(float(d @ tR[:, 0]) * 1000, 2)
            e["axis_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, float(p.R[:, 0] @ tR[:, 0]))))), 1)
        elif p.shape == "nut":
            yp, yt = _yaw(p.R), _yaw(tR)
            e["yaw60_deg"] = round(abs((math.degrees(yp - yt) + 30) % 60 - 30), 1)
            e["true_axis_z"] = round(float(tR[2, 2]), 2)
        if p.shape in ("nut", "washer"):
            c = abs(float(np.asarray(p.R, float)[:, 2] @ tR[:, 2]))
            e["axis_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 1)
        self.perc.append(e)

    # ------------------------------------------------------------------ release
    def _inhand(self, t, name: str, true_name: str, ps, Rs) -> dict:
        tp, tR = self._true(true_name)
        out = {"true_part": true_name}
        T = getattr(t, "T_sp", None)
        out["true_in_site_mm"] = _mm(Rs.T @ (tp - ps))
        if T is not None:
            tb, Rb = t.part_from_site(ps, Rs)
            out["assumed_in_site_mm"] = _mm(T[0])
            d = tp - np.asarray(tb, float)
            out["inhand_err_world_mm"] = _mm(d)
            out["inhand_err_xy_mm"] = round(float(np.linalg.norm(d[:2])) * 1000, 2)
            out["inhand_rot_deg"] = round(_ang(np.asarray(Rb, float), tR), 1)
            out["belief_world_mm"] = _mm(tb)
        out["true_world_mm"] = _mm(tp)
        return out

    def _start_release(self, t, step: int, q_live, q_cmd_prev, ps, Rs, p_cmd, R_cmd) -> None:
        name = t.held
        if name is None:
            return
        tn = self.true_held.get(name) or self._true_for(t, name, ps)
        goal = self._goal_for(tn) if tn else None
        rel: dict = {"t_r": step, "part": name, "kit": t.s.parts[name].kit_id if name in t.s.parts else None,
                     "true_part": tn, "prev_phase": self._prev_kind(), "n_release_so_far": len(self.releases)}
        env = self.cell.env
        if goal is not None:
            seat = env.seats.get(goal.seat) if goal.seat else None
            rel["goal"] = {"part": goal.part, "seat": goal.seat, "on": goal.on, "pose": getattr(goal, "pose", ""),
                           "seat_kind": getattr(seat, "kind", "on_bolt" if goal.on and not goal.seat else None)}
            if seat is not None:
                st = np.asarray(seat.xy, float) - self.base[:2]
                rel["seat_true_xy_mm"] = _mm(st)
                es = t.s.seats.get(goal.seat) if getattr(t.s, "seats", None) else None
                if es is not None:
                    rel["seat_est_xy_mm"] = _mm(np.asarray(es.xy, float))
                    rel["seat_err_xy_mm"] = _mm(np.asarray(es.xy, float) - st)
            elif goal.on:           # washer on a standing bolt: its axis
                bt = self._true(goal.on)[0]
                rel["seat_true_xy_mm"] = _mm(bt[:2])
                kit = env._parts[goal.on].part.part_id
                cand = [p for p in t.s.parts.values() if p.kit_id == kit]
                if cand:
                    pe = min(cand, key=lambda p: float(np.linalg.norm(np.asarray(p.pos, float)[:2] - bt[:2])))
                    rel["seat_est_xy_mm"] = _mm(np.asarray(pe.pos, float)[:2])
                    rel["seat_err_xy_mm"] = _mm(np.asarray(pe.pos, float)[:2] - bt[:2])
        if tn:
            rel["at_release"] = self._inhand(t, name, tn, ps, Rs)
            rel["measures_t_r"] = self._measures(goal)
        rel["lag_q_rad"] = [round(float(x), 5) for x in (q_cmd_prev - q_live)]
        rel["lag_flange_mm"] = _mm(p_cmd - ps)
        rel["site_live_mm"] = _mm(ps)
        rel["site_cmd_mm"] = _mm(p_cmd)
        rel["site_rot_err_deg"] = round(_ang(Rs, R_cmd), 2)
        T = getattr(t, "T_sp", None)
        if T is not None:       # what the teacher believes the part is at if the arm were exactly on its command
            pb_cmd, _ = t.part_from_site(p_cmd, R_cmd)
            rel["belief_at_cmd_world_mm"] = _mm(pb_cmd)
        rel["grasp"] = self.grasps[-1] if self.grasps and self.grasps[-1].get("part") == name else None
        rel["hist"] = [[(round_list(x) if isinstance(x, np.ndarray) else x) for x in h] for h in self.hist]
        rel["post"] = []
        rel["opened_step"] = None
        rel["_goal"] = goal
        self.releases.append(rel)
        self.active.append(rel)

    def _prev_kind(self) -> str:
        k = None
        for pid in reversed(self.ph):
            nm = self.names[pid]
            kind = nm.partition(":")[0]
            if kind != "release":
                return kind
        return k or "start"

    # ------------------------------------------------------------------ hooks
    def before(self, step: int, a) -> None:
        pol = self.pol
        ctrl = pol.ctrl
        t = ctrl.teacher if ctrl is not None else None
        view = pol.view
        phase = t.phase if t is not None else "none"
        dqv = np.asarray(a.values, float)
        q_live = view.live_q().copy()
        q_cmd = view.target().copy()
        if self.q_cmd_prev is None:
            self.q_cmd_prev = q_cmd - dqv
            self.p_cmd_prev, self.R_cmd_prev = self._site_cmd(self.q_cmd_prev)
        p_cmd_new, R_cmd_new = self._site_cmd(q_cmd)
        ps, Rs = view.site_pose()
        lag = self.q_cmd_prev - q_live
        lagmm = float(np.linalg.norm(self.p_cmd_prev - ps)) * 1000.0
        vcm = float(np.linalg.norm(p_cmd_new - self.p_cmd_prev)) / 0.05 * 1000.0
        self.ph.append(self._pid(phase))
        self.dq.append(int(round(float(np.max(np.abs(dqv))) * 1e4)))
        self.lag.append(int(round(float(np.max(np.abs(lag))) * 1e4)))
        self.lagmm.append(int(round(lagmm * 100)))
        self.vcm.append(int(round(vcm)))
        self.g.append(int(round(float(a.gripper) * 100)))
        try:
            qm, ql = self._qnow()
            if ql not in self.qlab_names:
                self.qlab_names.append(ql)
            self.qmin.append(int(round(qm * 1000)))
            self.qlab.append(self.qlab_names.index(ql))
        except Exception as exc:  # noqa: BLE001
            self.err = f"qnow: {type(exc).__name__}: {exc}"
            self.qmin.append(-1)
            self.qlab.append(-1)
        if t is not None:
            if id(t) != self._tid:
                self._tid, self._ne = id(t), 0
            ev = t.trace.events
            if len(ev) > self._ne:
                self.events.extend(str(e)[:110] for e in ev[self._ne:])
                self._ne = len(ev)
            h = getattr(ctrl.src, "hints", None)
            if h is not None:
                if id(h) != self._hid:
                    self._hid, self._nh = id(h), 0
                if len(h) > self._nh:
                    self.hints.extend(list(x) for x in h[self._nh:])
                    self._nh = len(h)
        # --- events keyed on phase changes
        if t is not None and phase != self.last_phase:
            kind, _, name = phase.partition(":")
            try:
                if kind in ("approach", "descend", "close") and name in t.s.parts:
                    self._perc(t, phase, step)
                if kind == "lift" and name in t.s.parts:
                    tn = self._true_for(t, name, ps)
                    if tn:
                        self.true_held[name] = tn
                        g = self._inhand(t, name, tn, ps, Rs)
                        g.update({"step": step, "part": name, "kit": t.s.parts[name].kit_id,
                                  "gap_mm": round(1000 * float(t.r.gap()), 2)})
                        self.grasps.append(g)
                if kind == "release":
                    self._start_release(t, step, q_live, self.q_cmd_prev, ps, Rs, self.p_cmd_prev, self.R_cmd_prev)
            except Exception as exc:  # noqa: BLE001
                self.err = f"{type(exc).__name__}: {exc} at step {step} phase {phase}"
            self.last_phase = phase
        # --- post-release bookkeeping (pads opened = the teacher no longer holds the part)
        for rel in list(self.active):
            k = step - rel["t_r"]
            try:
                if rel["opened_step"] is None and t is not None and (t.held is None or k > 60):
                    rel["opened_step"] = step
                    tn = rel.get("true_part")
                    if tn:
                        rel["after_open"] = {"step": step, "true_world_mm": _mm(self._true(tn)[0]),
                                             "measures": self._measures(rel["_goal"])}
                if k >= 0 and k <= POST:
                    rel["post"].append([step, [round(float(x), 5) for x in q_cmd], [round(float(x), 5) for x in q_live],
                                        _mm(p_cmd_new), _mm(ps), round(float(a.gripper), 2),
                                        round(float(view.gripper_obs()), 3),
                                        _mm(self._true(rel["true_part"])[0]) if rel.get("true_part") else None])
                if k == POST:
                    tn = rel.get("true_part")
                    if tn:
                        rel["after_post"] = {"step": step, "true_world_mm": _mm(self._true(tn)[0]),
                                             "measures": self._measures(rel["_goal"])}
                    self.active.remove(rel)
            except Exception as exc:  # noqa: BLE001
                self.err = f"{type(exc).__name__}: {exc} (post) step {step}"
                if rel in self.active:
                    self.active.remove(rel)
        # --- rolling pre-window (arrays rounded at snapshot time)
        tn = None
        if t is not None and t.held is not None:
            tn = self.true_held.get(t.held)
        self.hist.append([step, q_cmd, q_live, _mm(p_cmd_new), _mm(ps), round(float(a.gripper), 2),
                          round(float(view.gripper_obs()), 3),
                          _mm(self._true(tn)[0]) if tn else None, phase])
        self.q_cmd_prev, self.p_cmd_prev, self.R_cmd_prev = q_cmd, p_cmd_new, R_cmd_new

    def finish(self) -> dict:
        """Final part poses and goal measures; the row payload."""
        env = self.cell.env
        finals = {}
        for g in self.goals:
            finals[g.part] = self._measures(g)
        for rel in self.releases:
            g = rel.pop("_goal", None)
            tn = rel.get("true_part")
            if tn:
                rel["final"] = {"true_world_mm": _mm(self._true(tn)[0]), "measures": self._measures(g)}
                try:
                    d = np.asarray(rel["final"]["true_world_mm"]) - np.asarray(rel["at_release"]["true_world_mm"])
                    rel["moved_since_t_r_mm"] = [round(float(np.linalg.norm(d[:2])), 2), round(float(d[2]), 2)]
                except Exception:  # noqa: BLE001
                    pass
        seats = {}
        for n, s in env.seats.items():
            seats[n] = getattr(s, "kind", None)
        return {"v": 1, "phase_names": self.names, "ph": self.ph, "dq": self.dq, "lag": self.lag, "lagmm": self.lagmm,
                "vcm": self.vcm, "g": self.g, "qmin": self.qmin, "qlab": self.qlab, "qlab_names": self.qlab_names, "hints": self.hints, "events": self.events, "perc": self.perc,
                "grasps": self.grasps, "releases": self.releases, "goal_final": finals, "seat_kinds": seats,
                "base_mm": _mm(self.base), "error": self.err}
