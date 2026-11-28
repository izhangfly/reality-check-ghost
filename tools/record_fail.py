"""Record one camera-path episode as an MP4 (left | right / wrist | goal-left), with the teacher's current
phase, the gripper reading and the step written on every frame, so you can see where it goes wrong.

usage: python record_fail.py REPO STATE TASK SEED OUT.mp4 [PACK_DIR] [PROFILE]   (PROFILE: public | wide)
"""
import os
import sys

import cv2
import numpy as np

repo, state, task, seed, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
pack = sys.argv[6] if len(sys.argv) > 6 else ""
profile = sys.argv[7] if len(sys.argv) > 7 else "public"
os.chdir(repo)
sys.path.insert(0, repo)
sys.path.insert(0, os.path.join(repo, "tools"))
sys.path.insert(0, os.path.join(repo, "submission", "teacher"))
import eval_teacher_submission as m  # noqa: E402

m._init(state, pack, render=True, profile=profile)

from policy import teacher as T  # noqa: E402

LIVE = {}
_orig_act = T.TeacherPolicy.act


def _act(self, env):
    LIVE["pol"] = self
    return _orig_act(self, env)


T.TeacherPolicy.act = _act

frames = []
log = []


def phase():
    pol = LIVE.get("pol")
    try:
        t = pol.ctrl.teacher
        return str(getattr(t, "phase", "") or "")[:60]
    except Exception:
        return ""


def grab(obs, step):
    im = obs.images
    g = getattr(obs, "goal_images", {}) or {}

    def half(a):
        return cv2.resize(np.asarray(a), (320, 180), interpolation=cv2.INTER_AREA)

    blank = np.zeros((180, 320, 3), np.uint8)
    top = np.hstack([half(im["left"]), half(im["right"])])
    bot = np.hstack([half(im["wrist"]), half(g["left"]) if "left" in g else blank])
    f = np.vstack([top, bot, np.zeros((44, 640, 3), np.uint8)]).copy()
    f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    for (x, y, t) in ((5, 14, "left"), (325, 14, "right"), (5, 194, "wrist"), (325, 194, "goal (left view)")):
        cv2.putText(f, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    try:
        grip = float(obs.proprio["gripper"]) if isinstance(obs.proprio, dict) else float(getattr(obs, "gripper", np.nan))
    except Exception:
        grip = float("nan")
    ph = phase()
    cv2.putText(f, f"{task} seed {seed} step {step}  gripper {grip:.3f}", (5, 376), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(f, f"phase: {ph}", (5, 398), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    frames.append(f)
    if not log or log[-1][1] != ph:
        log.append((step, ph))


orig = m._official_step
count = {"n": 0}


def step(cell, action):
    r = orig(cell, action)
    count["n"] += 1
    if count["n"] % 2 == 0:
        grab(r.obs, count["n"])
    return r


m._official_step = step
res = m.run_one((task, seed, False))
print({k: res.get(k) for k in ("task", "seed", "success", "points", "steps", "error", "end_reason",
                               "quality_limit", "protective_stop")})
with open(out.replace(".mp4", "_phases.txt"), "w") as fh:
    fh.write(repr({k: res.get(k) for k in res if k not in ("trace",)}) + "\n")
    for s, p in log:
        fh.write(f"{s:5d}  {p}\n")
for _ in range(15):
    frames.append(frames[-1])
h, w = frames[0].shape[:2]
for fourcc in ("avc1", "mp4v"):
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*fourcc), 20, (w, h))
    if vw.isOpened():
        for f in frames:
            vw.write(f)
        vw.release()
        print("wrote", out, fourcc, len(frames), "frames")
        break
