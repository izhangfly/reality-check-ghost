"""GHOST grounding: text route + goal route + consensus, synthesised ghost, robot mask, propagation.

full_ground()   one SAM 3 (or GT / colour) pass over the third-person cameras (+ the goal image once per
                episode) -> Grounding + diagnostics. Used at step 0, on gripper events, every N steps.
Propagator      cheap per-camera mask propagation between full groundings: change detection against a
                background model gives the robot mask; once grasped, the target follows the gripper
                (masked template match of the gripper+target patch, falling back to the local robot
                centroid motion); destination and ghost stay fixed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from rc.common.types import THIRD_PERSON, Grounding

from .backends import Backend, is_robot_prompt
from .masks import (Instance, bottom_center, px_scale, centroid, color_name_mask, dilate, empty_like, erode, iou,
                    lab_distance, mean_lab, nms_instances, overlap_frac, resize_img, resize_mask, shift,
                    top_center, warp_affine)
from .parse import Parsed

TOP_CAMS = ("overhead",)
NO_DEST_FAMILIES = ("lift", "pick", "tip")


# ============================================================================= helpers
def _valid(ins: Instance, hw, cfg, robot: np.ndarray | None) -> bool:
    a = ins.area
    if a < max(6.0, cfg["min_instance_px"] * px_scale(hw) ** 2) or a > cfg["max_instance_frac"] * hw[0] * hw[1]:
        return False
    if robot is not None and robot.any() and overlap_frac(ins.mask, robot) > cfg["robot_overlap_drop"]:
        return False
    return True


def robot_mask(seg_cam: dict[str, list[Instance]], hw, cfg) -> np.ndarray:
    m = np.zeros(hw, bool)
    for p, insts in seg_cam.items():
        if is_robot_prompt(p):
            for i in insts:
                if i.score >= cfg["robot_min_score"] and i.area <= 0.6 * hw[0] * hw[1]:
                    m |= i.mask
    return m


def pool(seg_cam: dict[str, list[Instance]], hw, cfg, robot) -> list[Instance]:
    obj_p = cfg["sam3_object_prompt"]
    allins = []
    for p, insts in seg_cam.items():
        if is_robot_prompt(p):
            continue
        thr = cfg["pool_min_score"] if p == obj_p else cfg["text_min_score"]
        allins += [i for i in insts if i.score >= thr and _valid(i, hw, cfg, robot)]
    return nms_instances(allins, cfg["nms_iou"])


def text_pick(seg_cam, phrase: str | None, hw, cfg, robot, exclude: np.ndarray | None = None):
    """Best instance for a text phrase -> (instance or None, ambiguous flag)."""
    if not phrase:
        return None, False
    insts = [i for i in seg_cam.get(phrase, []) if i.score >= cfg["text_min_score"] and _valid(i, hw, cfg, robot)]
    if exclude is not None and exclude.any():
        insts = [i for i in insts if iou(i.mask, exclude) < 0.5 and overlap_frac(i.mask, exclude) < 0.6]
    if not insts:
        return None, False
    insts.sort(key=lambda i: -i.score)
    amb = len(insts) > 1 and insts[1].score > 0.8 * insts[0].score
    return insts[0], amb


def colour_fallback(pool_c: list[Instance], img, color: str, exclude: np.ndarray | None = None):
    """Text-route fallback when the phrase prompt finds nothing: the generic-object instance whose
    measured colour name matches the phrase colour (small objects often only show up as "object")."""
    if not color:
        return None, False
    cands = [i for i in pool_c if color_name_mask(img, i.mask) == color
             and (exclude is None or not exclude.any() or iou(i.mask, exclude) < 0.5)]
    if not cands:
        return None, False
    cands.sort(key=lambda i: -i.score)
    return cands[0], len(cands) > 1


# ============================================================================= goal route
@dataclass
class GoalRoute:
    target_cur: Instance | None = None
    target_goal: Instance | None = None
    dest_cur: Instance | None = None
    motion: list[tuple[float, int, int]] = field(default_factory=list)   # (score, cur idx, goal idx)
    ok: bool = False


def goal_route(cur_img, goal_img, cur_pool: list[Instance], goal_pool: list[Instance], robot_cur, robot_goal,
               cfg) -> GoalRoute:
    from scipy.optimize import linear_sum_assignment

    gr = GoalRoute()
    if not cur_pool or not goal_pool:
        return gr
    occl = robot_cur | robot_goal
    n, m = len(cur_pool), len(goal_pool)
    cost = np.zeros((n, m))
    for i, a in enumerate(cur_pool):
        la, ca, aa = a.lab(cur_img), a.centroid(), max(a.area, 1)
        for j, b in enumerate(goal_pool):
            lb, cb, ab = b.lab(goal_img), b.centroid(), max(b.area, 1)
            col = lab_distance(la, lb) / 15.0
            size = abs(np.log(aa / ab))
            pos = 0.5 * min(np.linalg.norm(ca - cb) / np.sqrt(aa), 2.0)
            cost[i, j] = col + size + pos if np.isfinite(col) else 99.0
    rows, cols = linear_sum_assignment(cost)
    matched_cur = set()
    scores = []
    for i, j in zip(rows, cols):
        if cost[i, j] > cfg["goal_match_max_cost"]:
            continue
        a, b = cur_pool[i], goal_pool[j]
        matched_cur.add(i)
        disp = np.linalg.norm(a.centroid() - b.centroid()) / np.sqrt(max(a.area, 1))
        shape = 1.0 - iou(a.mask & ~occl, b.mask & ~occl)
        scores.append((float(disp + shape), i, j))
    for i in range(n):        # vanished in the goal (usually a destination covered by the target): never the target
        if i not in matched_cur:
            scores.append((cfg["goal_move_thr"] - 0.01, i, -1))
    scores.sort(key=lambda t: -t[0])
    gr.motion = scores
    if not scores or scores[0][0] < cfg["goal_move_thr"]:
        return gr
    _, i, j = scores[0]
    return _goal_select(gr, i, j, cur_pool, {"pool": goal_pool}, cfg)


def _goal_select(gr: GoalRoute, i: int, j: int, cur_pool, goal_cache, cfg) -> GoalRoute:
    goal_pool = goal_cache["pool"]
    gr = GoalRoute(motion=gr.motion)
    gr.target_cur = cur_pool[i]
    gr.target_goal = goal_pool[j] if j >= 0 else None
    gr.ok = True
    if gr.target_goal is not None:
        ring = dilate(gr.target_goal.mask, max(3, int(round(10 * px_scale(gr.target_goal.mask.shape)))))
        best, bo = None, cfg["goal_dest_overlap"]
        for k, c in enumerate(cur_pool):
            if k == i or iou(c.mask, gr.target_cur.mask) > 0.3:
                continue
            o = overlap_frac(ring, c.mask)
            if o > bo:
                best, bo = c, o
        gr.dest_cur = best
    return gr


# ============================================================================= synthesised ghost
def synth_ghost(img: np.ndarray, tgt: np.ndarray, dst: np.ndarray | None, family: str, top_view: bool, cfg):
    """Target silhouette moved to where it should end up. Returns (mask, rgb) or (None, None)."""
    if tgt is None or not tgt.any():
        return None, None
    M = None
    c = centroid(tgt)
    if dst is not None and dst.any() and family not in ("lift", "tip"):
        if top_view:
            to = centroid(dst)
            frm = c
        elif family == "stack":
            frm, to = bottom_center(tgt), top_center(dst) + np.array([0.0, 2.0])
        else:
            frm, to = bottom_center(tgt), centroid(dst)
        d = to - frm
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
    elif family in ("lift", "pick"):
        if top_view:
            s = float(cfg["lift_scale_overhead"])
            M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), 0.0, s).astype(np.float32)
        else:
            ys = np.nonzero(tgt)[0]
            hpx = float(ys.max() - ys.min() + 1)
            M = np.float32([[1, 0, 0], [0, 1, -cfg["lift_px_frac"] * hpx]])
    elif family == "tip":
        piv = c if top_view else bottom_center(tgt)
        M = cv2.getRotationMatrix2D((float(piv[0]), float(piv[1])), -float(cfg["tip_angle_deg"]), 1.0)
        M = M.astype(np.float32)
        if not top_view:          # rotate about the bottom, then drop it onto the table again
            gm = warp_affine(tgt, M, nearest=True)
            if gm.any():
                dy = bottom_center(tgt)[1] - np.nonzero(gm)[0].max()
                M[1, 2] += dy
    if M is None:
        return None, None
    gm = warp_affine(tgt, M, nearest=True)
    if not gm.any():
        return None, None
    rgb = warp_affine(np.where(tgt[..., None], img, 0).astype(np.uint8), M, nearest=False)
    return gm, rgb


# ============================================================================= full grounding
@dataclass
class FullResult:
    grounding: Grounding
    info: dict


def _instance_name(ins: Instance | None, img, phrase: str) -> str:
    if phrase:
        return phrase
    if ins is None:
        return ""
    c = color_name_mask(img, ins.mask)
    return f"{c} object".strip()


def full_ground(backend: Backend, images: dict[str, np.ndarray], parsed: Parsed, goal: np.ndarray | None,
                cfg: dict, privileged=None, goal_cache: dict | None = None,
                prev: Grounding | None = None, prev_info: dict | None = None,
                robot_hint: dict[str, np.ndarray] | None = None, goal_camera: str | None = "overhead") -> FullResult:
    """One full grounding. goal_cache (mutable dict) keeps goal-image results for the episode.
    prev/prev_info (from an earlier full grounding) switch identity to tracking mode."""
    cams = [c for c in THIRD_PERSON if c in images]
    t_phrase = parsed.target.text if cfg["use_text_route"] else ""
    d_phrase = parsed.destination.text if (parsed.destination and cfg["use_text_route"]) else ""
    obj_p = cfg["sam3_object_prompt"]
    prompts = [p for p in dict.fromkeys([t_phrase, d_phrase, obj_p, *cfg["robot_prompts"]]) if p]
    seg_imgs = {c: images[c] for c in cams}
    goal_cache = goal_cache if goal_cache is not None else {}
    goal_ok = getattr(backend, "goal_ok", None)
    goal_view = "goal" if goal_camera == "overhead" else f"goal_{goal_camera}"
    use_goal = (cfg["use_goal_route"] and goal is not None and goal_camera in cams and "pool" not in goal_cache
                and (goal_ok is None or goal_ok(privileged, goal_view)))
    if use_goal:
        seg_imgs[goal_view] = resize_img(np.asarray(goal), images[goal_camera].shape[:2])
    seg = backend.segment(seg_imgs, prompts, privileged)
    if use_goal:
        g_img = seg_imgs[goal_view]
        g_rob = robot_mask(seg[goal_view], g_img.shape[:2], cfg)
        goal_cache.update(img=g_img, robot=g_rob, pool=pool(seg[goal_view], g_img.shape[:2], cfg, g_rob), seg=seg[goal_view])

    info: dict = {"cams": cams, "prompts": prompts, "text_target": {}, "text_dest": {}, "goal_target": None,
                  "goal_dest": None, "agree": None, "routes": [], "ambiguous": False}
    info["goal_camera"] = goal_camera if "pool" in goal_cache else None
    ov = goal_camera if goal_camera in cams else ("overhead" if "overhead" in cams else None)
    rob, pools = {}, {}
    for c in cams:
        hw = images[c].shape[:2]
        rob[c] = robot_mask(seg[c], hw, cfg)
        if robot_hint is not None and rob[c].sum() < 50 and robot_hint.get(c) is not None:
            rob[c] = robot_hint[c]
        pools[c] = pool(seg[c], hw, cfg, rob[c])

    g = Grounding(source=backend.name)
    g.robot = rob
    tracking = prev is not None and prev_info is not None

    if tracking:
        _track_identity(g, images, seg, pools, rob, cams, prev, prev_info, cfg, t_phrase, d_phrase)
        info.update({k: prev_info.get(k) for k in ("routes", "agree", "goal_target", "goal_dest", "ambiguous")})
        info["tracking"] = True
        info["target_lab"] = prev_info.get("target_lab", {})
        info["dest_lab"] = prev_info.get("dest_lab", {})
        g.target_name, g.destination_name = prev.target_name, prev.destination_name
        g.ghost_mask, g.ghost_rgb = prev.ghost_mask, prev.ghost_rgb
        g.confidence, g.source = prev.confidence, prev.source.split("+prop")[0]
        return FullResult(g, info)

    pc = parsed.target.color
    dc = parsed.destination.color if parsed.destination else ""
    no_dest = parsed.family in NO_DEST_FAMILIES
    is_gt = backend.name == "gt"
    fallback_ok = cfg.get("text_color_fallback", True) and not is_gt   # GT: a missing name means hidden

    def col_ok(img, ins, col):
        return ins is not None and (not col or inst_colour(img, ins) == col)

    # ---------------- text route (every camera); a direct prompt hit outranks a colour fallback
    text_t, text_d, t_rank = {}, {}, {}
    info["text_fallback"] = {}
    for c in cams:
        hw = images[c].shape[:2]
        ti, amb = text_pick(seg[c], t_phrase, hw, cfg, rob[c])
        direct = ti is not None and (is_gt or col_ok(images[c], ti, pc))
        if not direct:
            ti = None
            if t_phrase and fallback_ok:
                ti, amb = colour_fallback(pools[c], images[c], pc)
                info["text_fallback"][c] = ti is not None
        text_t[c] = ti
        t_rank[c] = -1.0 if ti is None else (2.0 if direct else 1.0) + ti.score
        if c == ov:
            info["ambiguous"] = amb
        di = None
        if d_phrase and not no_dest:
            excl = ti.mask if ti is not None else None
            di, _ = text_pick(seg[c], d_phrase, hw, cfg, rob[c], exclude=excl)
            if di is not None and not (is_gt or col_ok(images[c], di, dc)):
                di = None
            if di is None and fallback_ok and parsed.destination is not None:
                di, _ = colour_fallback(pools[c], images[c], dc, exclude=excl)
        text_d[c] = di
        info["text_target"][c] = ti.mask if ti is not None else None
        info["text_dest"][c] = di.mask if di is not None else None

    # ---------------- goal route (matching fixed camera), gated by the parsed target colour
    gr = GoalRoute()
    if cfg["use_goal_route"] and "pool" in goal_cache and ov:
        gr = goal_route(images[ov], goal_cache["img"], pools[ov], goal_cache["pool"], rob[ov], goal_cache["robot"],
                        cfg)
        if gr.ok and pc and not col_ok(images[ov], gr.target_cur, pc):
            alt = [(sc, i, j) for sc, i, j in gr.motion
                   if sc >= cfg["goal_move_thr"] and col_ok(images[ov], pools[ov][i], pc)]
            gr = _goal_select(gr, *alt[0][1:], pools[ov], goal_cache, cfg) if alt else GoalRoute(motion=gr.motion)
            info["goal_recoloured"] = True
        info["goal_motion"] = [round(x, 3) for x, _, _ in gr.motion[:4]]
    t_ov = text_t.get(ov) if ov else None
    if t_ov is not None and gr.motion and not (gr.ok and iou(gr.target_cur.mask, t_ov.mask) > cfg["consensus_iou"]):
        # the goal says which objects moved; if the text's choice is one of them, take it. An object that
        # vanished in the goal counts only when nothing else moved (e.g. a cube dropped into a bin).
        top = gr.motion[0][0]
        for sc, i, j in gr.motion:
            eligible = (sc >= cfg["goal_move_thr"] and sc >= top - 0.25) or (j < 0 and not gr.ok)
            if eligible and iou(pools[ov][i].mask, t_ov.mask) > cfg["consensus_iou"]:
                gr = _goal_select(gr, i, j, pools[ov], goal_cache, cfg)
                break
    info["goal_target"] = gr.target_cur.mask if gr.ok else None
    info["goal_dest"] = gr.dest_cur.mask if (gr.ok and gr.dest_cur is not None) else None

    # ---------------- target identity across all cameras
    targets: dict[str, Instance] = {}
    routes: list[str] = []
    conf = 0.0
    if gr.ok and t_ov is not None:
        info["agree"] = bool(iou(gr.target_cur.mask, t_ov.mask) > cfg["consensus_iou"])
        targets[ov] = gr.target_cur                       # goal wins on *what*
        conf, routes = (1.0 if info["agree"] else 0.5), ["text", "goal_diff"]
    elif gr.ok:
        targets[ov] = gr.target_cur
        conf, routes = 0.7, ["goal_diff"]
    elif t_ov is not None:
        targets[ov] = t_ov
        conf, routes = (0.5 if info["ambiguous"] or info.get("goal_recoloured") else 0.7), ["text"]
    text_trusted = info["agree"] is not False
    for c in cams:
        if c != ov and text_trusted and text_t[c] is not None:
            targets[c] = text_t[c]
    if targets and not routes:                             # found only in side views (hidden overhead)
        conf, routes = 0.6, ["text"]
    ref = ov if ov in targets else (max(targets, key=lambda c: t_rank.get(c, -1)) if targets else None)
    info["ref_cam"] = ref
    t_col = pc or (inst_colour(images[ref], targets[ref]) if ref else "")
    t_lab = targets[ref].lab(images[ref]) if ref else None
    for c in cams:
        if c not in targets and ref is not None and not (text_trusted and "text" in routes and t_phrase):
            # target known only from the goal route: associate by colour name + Lab
            same = [q for q in pools[c] if inst_colour(images[c], q) == t_col]
            m = _colour_match(same, images[c], t_lab, t_phrase, cfg)
            if m is not None:
                targets[c] = m

    # ---------------- destination: named destination per camera beats the goal heuristic
    dests: dict[str, Instance] = {}
    if not no_dest:
        for c in cams:
            if text_d[c] is not None:
                dests[c] = text_d[c]
        if ov and gr.ok and gr.dest_cur is not None and (not dc or col_ok(images[ov], gr.dest_cur, dc)):
            if ov in dests and iou(dests[ov].mask, gr.dest_cur.mask) <= cfg["consensus_iou"]:
                conf = min(conf, 0.5)
                info["dest_agree"] = False
            elif ov not in dests and not any(dests.values()):
                dests[ov] = gr.dest_cur
                d_ref = ov
                d_lab, d_col = gr.dest_cur.lab(images[ov]), dc or inst_colour(images[ov], gr.dest_cur)
                for c in cams:
                    if c != ov:
                        same = [q for q in pools[c] if inst_colour(images[c], q) == d_col and
                                (c not in targets or iou(q.mask, targets[c].mask) < 0.5)]
                        m = _colour_match(same, images[c], d_lab, d_phrase, cfg)
                        if m is not None:
                            dests[c] = m

    info["target_lab"], info["dest_lab"] = {}, {}
    for c in cams:
        tm = targets[c].mask if c in targets else empty_like(images[c])
        dm = dests[c].mask if c in dests else empty_like(images[c])
        g.target[c], g.destination[c] = tm, dm & ~tm
        info["target_lab"][c] = mean_lab(images[c], tm) if tm.any() else None
        info["dest_lab"][c] = mean_lab(images[c], dm) if dm.any() else None

    # ---------------- ghost
    synth = False
    goal_named = None
    if ov and "seg" in goal_cache and not (gr.ok and gr.target_goal is not None) and t_phrase:
        # target hidden in the current overhead view: take its goal appearance by name from the goal image
        gi = goal_cache["img"]
        cand, _ = text_pick(goal_cache["seg"], t_phrase, gi.shape[:2], cfg, goal_cache["robot"])
        if cand is not None and (is_gt or col_ok(gi, cand, pc)):
            goal_named = cand
    for c in cams:
        if c == ov and gr.ok and gr.target_goal is not None:
            gsrc = gr.target_goal
        elif c == ov and goal_named is not None:
            gsrc = goal_named
        else:
            gsrc = None
        if gsrc is not None:
            g.ghost_mask[c] = gsrc.mask.copy()
            g.ghost_rgb[c] = np.where(g.ghost_mask[c][..., None], goal_cache["img"], 0).astype(np.uint8)
            continue
        gm, rgb = synth_ghost(images[c], g.target[c], g.destination[c], parsed.family, c in TOP_CAMS, cfg)
        if gm is not None:
            g.ghost_mask[c], g.ghost_rgb[c] = gm, rgb
            synth = True
        else:
            g.ghost_mask[c] = empty_like(images[c])
            g.ghost_rgb[c] = np.zeros_like(images[c])

    info["routes"] = routes
    d_any = next(iter(dests.values()), None)
    g.target_name = _instance_name(targets.get(ref), images[ref] if ref else None, parsed.target.text)
    g.destination_name = (parsed.destination.text if parsed.destination else "") if not no_dest else ""
    if not g.destination_name and d_any is not None:
        dc_cam = next(c for c in cams if c in dests)
        g.destination_name = _instance_name(d_any, images[dc_cam], "")
    parts = [backend.name] + routes + (["synth_ghost"] if synth else [])
    g.source = "+".join(parts)
    g.confidence = float(conf if targets else 0.0)
    return FullResult(g, info)


def inst_colour(img, ins: Instance) -> str:
    """Colour word of an instance: from its GT name when it has one, else measured from the pixels."""
    if ins.name:
        from .gt_backend import name_color_noun
        col, _ = name_color_noun(ins.name)
        if col:
            return col
    return color_name_mask(img, ins.mask)


def _colour_match(cands: list[Instance], img, lab, phrase: str, cfg) -> Instance | None:
    if lab is None or not cands:
        return None
    best, bd = None, cfg["cross_view_max_de"]
    for ins in cands:
        d = lab_distance(ins.lab(img), lab)
        if phrase and phrase in ins.labels:
            d -= 8.0
        if d < bd:
            best, bd = ins, d
    return best


def _track_identity(g, images, seg, pools, rob, cams, prev: Grounding, prev_info, cfg, t_phrase, d_phrase):
    """Re-ground keeping identities: choose instances overlapping the propagated masks."""
    for c in cams:
        cands = list(pools[c])
        hw = images[c].shape[:2]
        for key, phrase, labd in (("target", t_phrase, prev_info.get("target_lab", {})),
                                  ("destination", d_phrase, prev_info.get("dest_lab", {}))):
            old = getattr(prev, key).get(c)
            new = None
            if old is not None and old.any():
                scored = [(iou(i.mask, old), i) for i in cands]
                scored.sort(key=lambda t: -t[0])
                if scored and scored[0][0] > 0.2:
                    new = scored[0][1]
            if new is None and labd and labd.get(c) is not None and phrase:
                # occluded or lost: only an instance the phrase itself returns may take over (never a
                # differently named object that merely has a similar colour)
                named = [i for i in cands if phrase in i.labels]
                new = _colour_match(named, images[c], labd[c], phrase, cfg)
            if new is not None:
                m = new.mask
            elif old is not None:
                m = old & ~rob[c]
            else:
                m = np.zeros(hw, bool)
            getattr(g, key)[c] = m
        g.destination[c] = g.destination[c] & ~g.target[c]


# ============================================================================= propagation
class CamPropagator:
    """Per-camera background model + robot/target propagation between full groundings.

    Change detection runs at cfg["prop_scale"] resolution against a background image taken at the
    last full grounding (robot and grasped target excluded). Pixels that were hidden behind the robot at
    that moment are classified with robot-vs-background colour histograms until they are seen as
    background, then learned. The grasped target follows the gripper by a masked template match of the
    gripper+target patch (fallback: local robot-mask centroid motion)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ready = False

    @staticmethod
    def _hist(img, mask):
        q = (img >> 4).astype(np.int32)
        idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
        h = np.bincount(idx[mask].ravel(), minlength=4096).astype(np.float32) + 0.5
        return h / h.sum()

    def _small(self, img):
        s = float(self.cfg.get("prop_scale", 0.5))
        h, w = img.shape[:2]
        if s != 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        k = int(self.cfg["prop_blur"] * s) | 1
        return cv2.GaussianBlur(img, (k, k), 0)

    def _sm(self, mask):
        return resize_mask(mask, self.shape_s)

    def reset_ref(self, img, robot, target, grasped: bool, step: int):
        self.shape = img.shape[:2]
        small = self._small(img)
        self.shape_s = small.shape[:2]
        self.bg = small.astype(np.int16)
        moving = robot | (target if grasped else np.zeros_like(robot))
        self.known = ~dilate(self._sm(moving), 2)
        self.h_rob = self._hist(small, self._sm(robot)) if robot.any() else None
        self.h_bg = self._hist(small, self.known)
        self.prev_moving_s = self._sm(moving)
        self.ref_moving_s = self.prev_moving_s.copy()
        self.prev_moving = moving.copy()
        self.prev_target = target.copy()
        self.prev_img = img
        self.step = step
        self.ready = True

    def step_to(self, img, step: int, grasped: bool):
        cfg = self.cfg
        s = float(cfg.get("prop_scale", 0.5))
        gap = max(1, step - self.step)
        small = self._small(img)
        J = small.astype(np.int16)
        diff = np.abs(J - self.bg).sum(-1)
        D = (diff > cfg["prop_change_thr"]) & self.known
        if cfg["prop_shadow_suppress"]:
            js, bs = J.sum(-1) + 1.0, self.bg.sum(-1) + 1.0
            ratio = js / bs
            cand = D & (ratio > 0.45) & (ratio < 0.92)
            if cand.any():
                chroma = np.abs(J[cand] / js[cand, None] - self.bg[cand] / bs[cand, None]).sum(-1)
                sh = np.zeros_like(D)
                sh[cand] = chroma < 0.04
                D &= ~sh
        q = (small >> 4).astype(np.int32)
        idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
        if self.h_rob is not None:
            pr, pb = self.h_rob[idx], self.h_bg[idx]
            U = ~self.known & (pr > pb)
            sure_bg = ~self.known & (pb > 4.0 * pr)
        else:
            U = np.zeros_like(D)
            sure_bg = ~self.known
        M = D | U
        M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
        k = px_scale(self.shape)
        budget_s = int(s * k * (cfg["prop_motion_px"] + cfg["prop_motion_px_per_step"] * (gap - 1)))
        if self.prev_moving_s.any():
            near = dilate(self.prev_moving_s | self.ref_moving_s, budget_s)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), connectivity=8)
            keep = np.zeros(n, bool)
            keep[np.unique(lab[near & M])] = True
            keep &= stats[:, cv2.CC_STAT_AREA] >= max(1, int(cfg["prop_min_component_px"] * (s * k) ** 2))
            keep[0] = False
            M = keep[lab]
        # learn newly revealed background (confidently not robot, not moving now)
        learn = sure_bg & ~dilate(M, 2)
        self.bg[learn] = J[learn]
        self.known |= learn
        self.prev_moving_s = M
        Mf = resize_mask(M, self.shape)
        tgt = self.prev_target
        if grasped and tgt.any():
            dx, dy = self._follow(img, Mf, int(budget_s / s))
            tgt = shift(tgt, dx, dy)
            Mf = Mf | tgt
        robot = Mf & ~tgt if grasped else Mf
        self.prev_moving, self.prev_target, self.prev_img, self.step = Mf, tgt, img, step
        return robot, tgt

    def _follow(self, img, M, budget) -> tuple[float, float]:
        """Image motion of the grasped target: masked template match of the gripper+target patch."""
        T0 = self.prev_target
        ys, xs = np.nonzero(T0)
        H, W = T0.shape
        pad = 6
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        tmpl = self.prev_img[y0:y1, x0:x1]
        tmask = (self.prev_moving[y0:y1, x0:x1] | T0[y0:y1, x0:x1]).astype(np.uint8)
        sx0, sx1 = max(0, x0 - budget), min(W, x1 + budget)
        sy0, sy1 = max(0, y0 - budget), min(H, y1 + budget)
        search = img[sy0:sy1, sx0:sx1]
        if tmask.sum() > 20 and search.shape[0] > tmpl.shape[0] and search.shape[1] > tmpl.shape[1]:
            try:
                r = cv2.matchTemplate(search, tmpl, cv2.TM_SQDIFF, mask=np.repeat(tmask[..., None], 3, -1))
                r = np.nan_to_num(r, nan=np.inf)
                mn, _, loc, _ = cv2.minMaxLoc(r)
                rms = np.sqrt(max(mn, 0.0) / (3.0 * tmask.sum()))   # TM_SQDIFF can dip below 0 by rounding
                if rms < self.cfg.get("prop_follow_max_rms", 30.0):
                    return float(sx0 + loc[0] - x0), float(sy0 + loc[1] - y0)
            except cv2.error:
                pass
        # fallback: local robot-mask centroid motion
        c0 = centroid(T0)
        win = np.zeros(T0.shape, np.uint8)
        cv2.circle(win, (int(c0[0]), int(c0[1])), int(self.cfg["prop_local_radius"] * px_scale(T0.shape)), 1, -1)
        win = win.astype(bool)
        a, b = centroid(self.prev_moving & win), centroid(M & dilate(win, budget))
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            return 0.0, 0.0
        d = b - a
        return float(d[0]), float(d[1])


def target_touches_robot(g: Grounding, px: int) -> bool:
    for c, t in g.target.items():
        r = g.robot.get(c)
        if t is not None and r is not None and t.any() and r.any() and \
                (dilate(t, max(2, int(round(px * px_scale(t.shape))))) & r).any():
            return True
    return False


def erode_safe(m, r):
    return erode(m, r) if m.sum() > 4 * r * r else m
