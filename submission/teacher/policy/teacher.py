"""GHOST teacher-line policy: perception -> FastenerState -> scripted teacher skills -> joint deltas.

Judge-time code: imports only this folder (`ghost/`), NumPy and what the judged image ships. No simulator, no
network; everything else loads from RC_WEIGHTS_DIR (/weights). act() is a pure function of the request: answers are
memoised by (episode_id, step), and a new episode (new id or step 0) resets the controller.

The controller is `ghost.controller.make_controller(view, state)` once the teacher skills are vendored into
`ghost/` (`tools/build_teacher_submission.py`); until then, and whenever the controller raises, the policy holds
still with the gripper open (a valid, safe action).
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# The judged image ships rc_sdk; outside it use ./rc_sdk (appended, so an installed copy wins). `HERE` on sys.path
# makes ./rc_sdk look like a namespace package; a regular package later on the path still takes precedence.
if str(HERE / "rc_sdk") not in sys.path:
    sys.path.append(str(HERE / "rc_sdk"))
from rc_sdk.policy import Policy  # noqa: E402

MAX_JOINT_DELTA = (0.05,) * 6     # schema v3 action boundary: 0.05 rad per step on every joint
DEBUG = os.environ.get("RC_TEACHER_DEBUG") == "1"
# Per-episode compute guards. The judge allows 90 s of /act time per episode (transport included, ~23 ms a call:
# up to ~28 s over 1200 calls). Past EP_LEAN_S of our own compute, perception is skipped (the teacher runs on the
# last state); past EP_HOLD_S the policy only holds still, so the episode can never run out of /act budget.
EP_LEAN_S = float(os.environ.get("RC_TEACHER_LEAN_S", "35"))
EP_HOLD_S = float(os.environ.get("RC_TEACHER_HOLD_S", "50"))
# RC_TEACHER_RESTART=1: an exception inside the teacher ends its generator, and from then on the controller would only
# hold still (a silent miss at the step limit). With the flag the controller is built again from the current state
# (at most RESTART_MAX times an episode), so a skill bug costs steps, not the repetition.
RESTART = os.environ.get("RC_TEACHER_RESTART", "1") == "1"
RESTART_MAX = 12
# RC_GHOST_TRACE=1: compact stdout lines for the PUBLIC task ids only (a scene line, one roll-up line per
# TRACE_EVERY steps, every exception, an end line). Budget: <= ~16 lines and ~4 KiB per repetition.
TRACE = os.environ.get("RC_GHOST_TRACE", "1") == "1"
TRACE_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
TRACE_EVERY = 100
GOAL_VIEWS = os.environ.get("RC_GOAL_VIEWS", "1") == "1"     # ghost/goal_views.py cross-check (on since sub6; RC_GOAL_VIEWS=0 turns it off)
# TeacherConfig.act_chunk (> 1): one /act answers up to that many steps as an `action_chunk` (docs/api.md: the
# runner applies the elements in order, one 20 Hz step each, then calls /act again) while the teacher is in a
# free-space move. Each further element comes from the teacher stepped on a predicted request: the joint target it
# tracks itself (RuntimeView.commit, governed step by step from the advancing target) and joint_pos = the teacher's
# servo setpoint model (fastener_safety.servo_filter_step) minus the setpoint-to-joint offset seen in the last real
# request; the gripper reading and the perception state are held. A chunk only opens when that real request shows
# the arm tracking freely (setpoint error under CHUNK_FREE_RAD / CHUNK_FREE_V, no contact excess, governor not in its
# soft mode) and the phase has had CHUNK_PHASE_AGE real requests already (never the first steps after a release or
# a grasp). The chunk ends before the move's last CHUNK_MARGIN steps, at any phase change, look hint, teacher event,
# gripper or held-part change, so every contact-sensitive step (descend, close, insert, release, probes, looks) is
# still computed from a fresh request.
CHUNK_MAX = 16
CHUNK_MARGIN = 2
CHUNK_FREE_RAD = 0.035       # free motion (truth, 1300 steps): |setpoint - joint_pos| <= 0.029 rad
CHUNK_FREE_V = 0.20          # ... and the setpoint error's servo-driven flange speed <= 0.16 m/s
CHUNK_EXCESS = 0.02          # rad beyond the recent steps' lag (fastener_safety.contact_excess; ~0.05 = contact)
CHUNK_PHASE_AGE = 1
# Clearance: an unseen contact inside a chunk cannot be reacted to (the governor's contact checks need the measured
# joints; a verify move snagging the part it just released stored a servo error that snapped to 1.03 m/s, tr118
# s4174116). Every element starts with the palm this high above the table and above the fixture's top, and a held part
# this far clear of both (Teacher._held_clear).
CHUNK_CLEAR_TABLE = 0.15
CHUNK_CLEAR_FIXTURE = 0.10
CHUNK_CLEAR_HELD = 0.06
CHUNK_DEBUG = os.environ.get("RC_CHUNK_DEBUG") == "1"
CHUNK_PHASES = ("approach", "carry", "lift", "done", "relook", "verify", "rescan", "redetect")   # moves before a look: the look itself (after its hint) is never chunked


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class TeacherPolicy(Policy):
    def __init__(self) -> None:
        self._ep: Any = None
        self._last: tuple | None = None
        self.view = None
        self.state = None
        self.ctrl = None
        self.errors = 0
        self.act_times: deque = deque(maxlen=4096)    # bounded: the server lives across many episodes
        self.ep_compute = 0.0           # this episode's act() seconds (the judge's /act budget is 90 s per episode)
        self.lean = False               # over EP_LEAN_S: skip perception, keep the last state
        self._goals, self._ordered, self.plan_notes = None, False, []
        self.restarts = 0               # this episode's controller restarts after a teacher exception
        self._tr: dict[str, Any] = {}   # RC_GHOST_TRACE state for this episode
        self.ep_stats: dict[str, Any] = {}   # this episode's /act calls, steps and chunks per phase kind
        self._chunk_n = 1               # TeacherConfig.act_chunk for this episode
        self._cap_s = 0.0               # TeacherConfig.act_call_cap_s for this episode
        self._job = None                # act_call_cap_s: the call still computing in its worker thread
        self._ph_seen = ("", 0)         # act_chunk: (phase, real requests answered in it)

    # ------------------------------------------------------------ trace (public task ids only)
    def _say(self, text: str) -> None:
        try:
            print(("[ghost] " + text)[:900], flush=True)
        except BaseException:  # noqa: BLE001  a closed stdout must never cost a step
            pass

    def _trace_on(self, obs: dict[str, Any]) -> bool:
        return TRACE and str(obs.get("task_id") or "") in TRACE_TASKS

    def _trace_exc(self, where: str, step: Any) -> None:
        tr = self._tr
        if not tr.get("on") or tr.get("exc", 0) >= 6:
            return
        tr["exc"] = tr.get("exc", 0) + 1
        et, ev, tb = sys.exc_info()
        frames = traceback.extract_tb(tb)[-3:] if tb is not None else []
        at = "<".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in reversed(frames))
        phase = getattr(getattr(self.ctrl, "teacher", None), "phase", "-")
        self._say(f"ep={tr.get('ep')} step={step} EXC {where} {getattr(et, '__name__', et)}: {str(ev)[:160]} "
                  f"at {at} phase={phase} restarts={self.restarts}")

    def _trace_scene(self, obs: dict[str, Any], step: Any) -> None:
        st, tr = self.state, self._tr
        mm = lambda v: int(round(float(v) * 1000))      # noqa: E731
        parts = ";".join(f"{n}:{p.kit_id}:{p.cls()}:{mm(p.pos[0])},{mm(p.pos[1])}"
                         for n, p in list(st.parts.items())[:14])
        goals = ",".join(f"{g.part}>{g.seat or g.on}" for g in (st.goals or []))
        fx = st.fixture
        fix = f"{mm(fx.x)},{mm(fx.y)},{math.degrees(fx.yaw):.1f}deg" if fx is not None else "-"
        est = getattr(self._perception, "_EST", None)
        info = getattr(est, "fixture_info", None) or {}
        cams = []
        for n, (cp, cm) in sorted((getattr(est, "cams0", None) or {}).items()):
            try:                                    # camera position (mm) and the heading of its view axis
                cm = np.asarray(cm, float)
                cams.append(f"{n}:{mm(cp[0])},{mm(cp[1])},{mm(cp[2])},{math.degrees(math.atan2(cm[1, 2], cm[0, 2])):.1f}deg")
            except Exception:  # noqa: BLE001
                cams.append(f"{n}:?")
        cams = ";".join(cams)
        self._say(f"ep={tr.get('ep')} task={obs.get('task_id')} step={step} SCENE instr=\"{str(obs.get('instruction') or '')[:200]}\" "
                  f"ordered={int(bool(st.ordered))} goals={goals} fix={fix} conf={str(info.get('fixture_confidence', '-'))[:5]} "
                  f"cams={cams} parts={parts} notes={'|'.join(self.plan_notes)[:160]}")

    def _trace_step(self, obs: dict[str, Any], step: Any, force: bool = False) -> None:
        """One roll-up line per TRACE_EVERY steps: the phase changes and the teacher's events since the last line."""
        tr = self._tr
        if not tr.get("on"):
            return
        if not tr.get("scene") and self.state is not None and (getattr(self.state, "goals", None) or
                                                               (isinstance(step, int) and step >= 5)):
            tr["scene"] = True
            self._trace_scene(obs, step)
        t = getattr(self.ctrl, "teacher", None)
        if t is None or not isinstance(step, int):
            return
        tr["last"] = (step, getattr(t, "phase", "-"), len(getattr(t, "placed", {}) or {}),
                      bool(getattr(self.ctrl, "done", False)))
        ended = tr["last"][3] and not tr.get("done_said")
        if not (force or ended or step - tr.get("at", 0) >= TRACE_EVERY) or tr.get("lines", 0) >= 14:
            return
        ph, ev = t.trace.phases, t.trace.events
        if tr.get("tid") != id(t):                       # a new controller: its lists start again
            tr["tid"], tr["np"], tr["ne"] = id(t), 0, 0
        new_p, new_e = ph[tr["np"]:], ev[tr["ne"]:]
        if not (new_p or new_e or force or ended) and step - tr.get("said", 0) < 3 * TRACE_EVERY:
            tr["at"] = step                              # nothing new: no line (one every 3 windows at most)
            return
        if ended:
            tr["done_said"] = True
        tr["at"], tr["said"], tr["lines"] = step, step, tr.get("lines", 0) + 1
        tr["np"], tr["ne"] = len(ph), len(ev)
        ps = ",".join(f"{s}:{n}" for s, n in new_p[-14:])
        bad = [e for e in new_e if "error" in str(e)]    # a skill error caught inside the teacher: always shown
        es = "|".join(str(e)[:90] for e in (bad[-2:] + [e for e in new_e if e not in bad][-2:]))
        self._say(f"ep={tr.get('ep')} step={step} phase={t.phase} held={getattr(t, 'held', None)} "
                  f"placed={','.join(getattr(t, 'placed', {}) or {})} done={int(tr['last'][3])} err={self.errors - tr.get('err0', 0)} "
                  f"act_s={self.ep_compute:.1f} ph(+{len(new_p)})={ps} ev(+{len(new_e)})={es}")

    def _trace_end(self) -> None:
        tr = self._tr
        if tr.get("on") and tr.get("last"):
            step, phase, placed, done = tr["last"]
            self._say(f"ep={tr.get('ep')} END last_step={step} phase={phase} placed={placed} done={int(done)} "
                      f"err={self.errors - tr.get('err0', 0)} restarts={self.restarts} act_s={self.ep_compute:.1f}")

    def load(self) -> None:
        if TRACE:
            try:                        # a crash in native code (no Python exception) leaves its stack on stderr
                import faulthandler
                faulthandler.enable()
            except Exception:  # noqa: BLE001
                pass
        pdir = str(HERE / "ghost" / "perception")       # vendored vlm_local (perception) imports as top level
        if pdir not in sys.path:
            sys.path.insert(0, pdir)
        from ghost import perception
        from ghost.arm import NumpyArm
        from ghost.runtime_view import RuntimeView
        perception.load(str(weights_dir()))
        self._perception = perception
        self.view = RuntimeView()
        NumpyArm().solve(self.view.target(), np.array([0.6, 0.0, 0.3]),
                         np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), iters=5)  # warm the NumPy paths
        try:
            from ghost.controller import make_controller  # vendored teacher skills
            self._make_controller = make_controller
        except ImportError:
            self._make_controller = None
        print(f"[teacher] loaded (controller={'teacher' if self._make_controller else 'hold'}, "
              f"perception={'stub' if getattr(perception, 'STUB', False) else 'real'})", flush=True)

    def _plan(self, obs: dict[str, Any]) -> None:
        """Perception gave parts but no goals: ground the instruction on them (vendored planner). Re-planned until
        it yields goals; then the goals ride along in every later state (the source keeps them)."""
        from ghost.goals import plan_goals
        goals, ordered, notes = plan_goals(str(obs.get("instruction") or ""), self.state)
        self.plan_notes = notes
        if goals:                       # keep the first non-empty plan for the whole episode
            self._goals, self._ordered = goals, ordered

    def _goal_views(self, obs: dict[str, Any]) -> None:
        """RC_GOAL_VIEWS=1: cross-check the step-0 goals (part identity, size, decoys) against the goal views
        (ghost/goal_views.py). Rewrites the estimator's state, so later looks keep the result."""
        est = getattr(self._perception, "_EST", None)
        if est is None or getattr(est, "state", None) is None:
            return
        try:
            from ghost import goal_views
            gv = goal_views.apply(obs, est)
        except Exception:  # noqa: BLE001  the planner's goals stand
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            return
        if gv is not None:
            self.state = est._out(est.state)
            self.plan_notes = [f"goal_views: {n}" for n in gv.get("notes", [])]

    # ------------------------------------------------------------ act
    @staticmethod
    def _wire(dq: np.ndarray, grip: float) -> dict[str, Any]:
        vals = []
        for i in range(6):
            v = float(dq[i]) if i < len(dq) and math.isfinite(float(dq[i])) else 0.0
            vals.append(max(-MAX_JOINT_DELTA[i] * 0.999, min(MAX_JOINT_DELTA[i] * 0.999, v)))
        g = float(grip) if math.isfinite(float(grip)) else 1.0
        return {"type": "joint_delta", "values": vals, "gripper": max(0.0, min(1.0, g))}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """act_call_cap_s > 0: the call runs in a worker thread; past the cap it answers a hold (zero delta, the
        last gripper command, the tracked target unchanged) and a later call hands out the finished action instead
        of starting new work. A new episode waits for the old work first. Off (0): the plain call."""
        if self._cap_s <= 0 and self._job is None:
            return self._act_safe(obs)
        try:
            return self._act_capped(obs)
        except BaseException:  # noqa: BLE001  never raise from act()
            self.errors += 1
            return self._wire(np.zeros(6), 1.0)

    def _hold_now(self) -> dict[str, Any]:
        g = 1.0
        try:
            g = float(self.view.grip_cmd) if self.view is not None and self.ctrl is not None else 1.0
        except BaseException:  # noqa: BLE001
            pass
        return self._wire(np.zeros(6), g)

    def _act_capped(self, obs: dict[str, Any]) -> dict[str, Any]:
        import threading
        key = (obs.get("episode_id"), obs.get("step", 0)) if isinstance(obs, dict) else None
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        job = self._job
        if job is not None:
            new_ep = isinstance(obs, dict) and (obs.get("episode_id") != self._ep or obs.get("step", 0) == 0)
            job["done"].wait(None if new_ep else self._cap_s)
            if not job["done"].is_set():
                act = self._hold_now()
                self.ep_stats["cap_holds"] = self.ep_stats.get("cap_holds", 0) + 1
                self._last = (key, act)
                return act
            self._job = None
            if not new_ep:
                act = job["out"] if job["out"] is not None else self._hold_now()
                self._last = (key, act)        # the finished work answers this call; this request is skipped
                return act
        job = {"done": threading.Event(), "out": None}

        def work():
            try:
                job["out"] = self._act_safe(obs)
            finally:
                job["done"].set()
        threading.Thread(target=work, daemon=True, name="teacher-act").start()
        if job["done"].wait(self._cap_s if self._cap_s > 0 else None):
            return job["out"] if job["out"] is not None else self._hold_now()
        self._job = job
        self.ep_stats["cap_fires"] = self.ep_stats.get("cap_fires", 0) + 1
        act = self._hold_now()
        self._last = (key, act)
        return act

    def _act_safe(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Never raises, whatever happens inside: an exception escaping the server's handler thread (even a
        BaseException such as SystemExit) closes the connection without a response, which the judge counts as
        `policy_timeout`. Any failure answers with a hold (zero delta, last gripper command)."""
        t0 = time.perf_counter()
        try:
            return self._act(obs)
        except BaseException:  # noqa: BLE001
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            if TRACE:
                try:
                    self._trace_exc("outer", obs.get("step") if isinstance(obs, dict) else None)
                except BaseException:  # noqa: BLE001
                    pass
            g = 1.0
            try:
                g = float(self.view.grip_cmd) if self.view is not None and self.ctrl is not None else 1.0
            except BaseException:  # noqa: BLE001
                pass
            return self._wire(np.zeros(6), g)
        finally:
            dt = time.perf_counter() - t0
            self.act_times.append(dt)
            self.ep_compute += dt

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(obs, dict):
            return self._wire(np.zeros(6), 1.0)
        ep, step = obs.get("episode_id"), obs.get("step", 0)
        key = (ep, step)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        if self.view is None:
            self.load()
        proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
        if ep != self._ep or step == 0:
            self._ep = ep
            self.view.reset(proprio)
            self.state = None
            self.ctrl = None
            self._goals, self._ordered, self.plan_notes = None, False, []
            if TRACE:
                self._trace_end()           # the previous episode's end line (no call marks an episode's end)
                self._tr = {"on": self._trace_on(obs), "ep": str(ep)[:48], "err0": self.errors}
            self.ep_compute, self.lean = 0.0, False
            self.restarts = 0
            self.ep_stats = {"calls": 0, "steps": 0, "chunks": 0, "phase": {}}
            try:
                from ghost.fastener_teacher import TeacherConfig
                c = TeacherConfig()
                self._chunk_n = max(1, min(CHUNK_MAX, int(getattr(c, "act_chunk", 1) or 1)))
                self._cap_s = float(getattr(c, "act_call_cap_s", 0.0) or 0.0)
            except Exception:  # noqa: BLE001
                self._chunk_n, self._cap_s = 1, 0.0
        else:
            self.view.update(proprio)
        dq, grip = np.zeros(6), self.view.grip_cmd if self.ctrl is not None else 1.0
        if self.ctrl is not None and self.ep_compute > EP_HOLD_S:     # out of compute: hold, keep the grip
            dq, grip = self.view.commit(dq, grip)
            action = self._wire(dq, grip)
            self._count(1)
            self._last = (key, action)
            return action
        if not self.lean and self.ep_compute > EP_LEAN_S:
            self.lean = True
            print(f"[teacher] episode compute {self.ep_compute:.1f} s: perception off for the rest", flush=True)
        try:
            if not (self.lean and self.state is not None):
                self.state = self._perception.estimate(obs, self.state)
            if GOAL_VIEWS and step == 0 and self.state is not None:
                self._goal_views(obs)
            if self.state is not None and not getattr(self.state, "goals", None):
                if self._goals is None:
                    self._plan(obs)
                self.state.goals, self.state.ordered = list(self._goals or []), self._ordered
            if self.ctrl is not None and self.state is not None and getattr(self.state, "goals", None) and \
                    not getattr(self.ctrl.teacher, "_goals_at_start", True):
                # the controller started on an empty plan (the teacher fixes its goal list on the first step and
                # would park forever): goals exist now, so start it again
                self.ctrl = None
            if self.ctrl is None and self._make_controller is not None and self.state is not None:
                self.ctrl = self._make_controller(self.view, self.state,
                                                  hint_fn=getattr(self._perception, "hint", None))
            if self.ctrl is not None:
                dq, grip = self.ctrl.step(self.state, self.view)
        except Exception:  # noqa: BLE001  a skill bug holds this step; the next step tries again
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            if TRACE:
                self._trace_exc("act", step)
            dq = np.zeros(6)
            if RESTART and self.ctrl is not None and self.restarts < RESTART_MAX and \
                    not getattr(self.ctrl, "done", False) and getattr(self.ctrl.gen, "gi_frame", 1) is None:
                # the teacher's generator ended on this exception: build a new controller from the current state
                # on the next call (it plans again; the gripper command is kept for this step)
                self.restarts += 1
                self.ctrl = None
                grip = self.view.grip_cmd
        if TRACE:
            try:
                self._trace_step(obs, step)
            except Exception:  # noqa: BLE001  tracing never changes the action
                pass
        dq, grip = self.view.commit(dq, grip)
        action = self._wire(dq, grip)
        actions = [action]
        if self._chunk_n > 1 and self.ctrl is not None:
            t = self.ctrl.teacher
            ph = getattr(t, "phase", "")
            self._ph_seen = (ph, self._ph_seen[1] + 1 if self._ph_seen[0] == ph else 1)
            if self._ph_seen[1] > CHUNK_PHASE_AGE and self._free_tracking(t):
                t1 = time.perf_counter()
                actions += self._chunk_more(proprio, grip)
                self.ep_stats["chunk_ms_max"] = max(self.ep_stats.get("chunk_ms_max", 0.0),
                                                    round(1000 * (time.perf_counter() - t1), 1))
        self._count(len(actions))
        if len(actions) > 1:
            action = {"type": "action_chunk", "actions": actions}
            self.ep_stats["chunks"] = self.ep_stats.get("chunks", 0) + 1
        self._last = (key, action)
        return action

    # ------------------------------------------------------------ act_chunk
    def _count(self, n: int) -> None:
        st = self.ep_stats
        if CHUNK_DEBUG:          # eval-only per-call trace (RC_CHUNK_DEBUG=1)
            try:
                t = self.ctrl.teacher
                live = self.view.live_q()
                st.setdefault("trace", []).append(
                    [st.get("steps", 0), t.phase, n, int(t.chunk_left), int(t._soft_left),
                     round(float(np.max(np.abs(np.asarray(t._qf) - live))), 4), self._ph_seen[1]])
            except Exception:  # noqa: BLE001
                pass
        st["calls"] = st.get("calls", 0) + 1
        st["steps"] = st.get("steps", 0) + n
        t = getattr(self.ctrl, "teacher", None)
        kind = (getattr(t, "phase", "") or "none").split(":")[0] if t is not None else "none"
        ph = st.setdefault("phase", {}).setdefault(kind, [0, 0])
        ph[0] += n
        ph[1] += 1
        if t is not None and kind in CHUNK_PHASES and int(getattr(t, "chunk_left", 0)) >= CHUNK_MARGIN:
            st["free_calls"] = st.get("free_calls", 0) + 1       # calls that could have opened a chunk

    def _chunk_ok(self, t, mark) -> bool:
        """May the teacher's next step be computed without a fresh request? `mark` = state after the first step."""
        if self.ctrl.done:
            return True
        if getattr(t, "idle", False):
            return t.phase == mark[0]
        return ((t.phase or "").split(":")[0] in CHUNK_PHASES and t.phase == mark[0]
                and int(getattr(t, "chunk_left", 0)) >= CHUNK_MARGIN and getattr(t, "_cal_reads", None) is None
                and len(self.ctrl.src.hints) == mark[1] and len(t.trace.events) == mark[2] and t.held == mark[3]
                and self._clear_of_scene(t))

    def _clear_of_scene(self, t) -> bool:
        """The commanded pose (after the last element) is well clear of the table, the fixture and, for a held part,
        its own clearance."""
        try:
            from ghost.kin import fk_pose
            q = self.view.target()
            z = float(fk_pose(q)[0][2])
            s = t.s
            if z < float(s.table_z) + CHUNK_CLEAR_TABLE:
                return False
            fx = getattr(s, "fixture", None)
            if fx is not None:
                trays = [st.top_z for st in s.seats.values() if getattr(st, "kind", None) == "tray"]
                top = max([float(fx.block_top_z)] + [float(x) for x in trays])
                if z < top + CHUNK_CLEAR_FIXTURE:
                    return False
            return t.held is None or bool(t._held_clear(q, margin=CHUNK_CLEAR_HELD))
        except Exception:  # noqa: BLE001  unknown: no chunk
            return False

    def _free_tracking(self, t) -> bool:
        """The real request shows the arm following the servo setpoint model freely (no contact holding it back)."""
        try:
            from ghost.fastener_safety import contact_excess, servo_speed
            live, qf = self.view.live_q(), np.asarray(t._qf, float)
            if getattr(t, "_soft_left", 0) > 0 or float(np.max(np.abs(qf - live))) > CHUNK_FREE_RAD:
                return False
            if servo_speed(live, qf, np.zeros(6)) > CHUNK_FREE_V:
                return False
            prev = np.max(np.abs(t._dq_sent), axis=0)
            return contact_excess(t.q, live, prev) < CHUNK_EXCESS
        except Exception:  # noqa: BLE001  unknown: no chunk
            return False

    def _chunk_more(self, proprio: dict[str, Any], grip0: float) -> list:
        from ghost.fastener_safety import servo_filter_step
        t = self.ctrl.teacher
        mark = (t.phase, len(self.ctrl.src.hints), len(t.trace.events), t.held)
        out: list = []
        base = {k: v for k, v in proprio.items() if k not in ("ee_pos", "ee_quat")}
        qf = np.asarray(t._qf, float).copy()              # setpoint model at this real request
        off = qf - self.view.live_q()                      # setpoint -> joint_pos offset, held over the chunk
        try:
            while len(out) + 1 < self._chunk_n and self._chunk_ok(t, mark):
                if self.ep_compute > EP_HOLD_S:
                    break
                qf = servo_filter_step(qf, self.view.target())     # the setpoint after the element just sent
                pred = dict(base)
                pred["joint_pos"] = [float(x) for x in (qf - off)]
                self.view.update(pred)
                dq, grip = self.ctrl.step(self.state, self.view)
                dq, grip = self.view.commit(dq, grip)
                out.append(self._wire(dq, grip))
                if abs(float(grip) - grip0) > 1e-9:
                    break          # (never inside a move: its gripper command is fixed) sent, and the chunk ends
        except Exception:  # noqa: BLE001  as in _act: this step holds; a dead generator restarts on the next call
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            if RESTART and self.ctrl is not None and self.restarts < RESTART_MAX and \
                    not getattr(self.ctrl, "done", False) and getattr(self.ctrl.gen, "gi_frame", 1) is None:
                self.restarts += 1
                self.ctrl = None
            dq, g = self.view.commit(np.zeros(6), self.view.grip_cmd)
            out.append(self._wire(dq, g))
        finally:
            self.view.proprio = proprio       # the real request stays the reference until the next one
        return out
