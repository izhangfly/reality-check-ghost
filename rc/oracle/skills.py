"""Skill library for the scripted oracle. Each skill maps the current state to a Cartesian command
(TCP position target, closing-axis yaw or None, gripper opening, speed). The oracle re-runs them every
step from fresh privileged state, so nothing here holds a precomputed trajectory."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rc.oracle.progress import Body, grasp_pose, nearest_yaw

OPEN, CLOSED = 1.0, 0.0
CLEAR = 0.05                 # empty-gripper clearance over obstacles (fingertips are ~5 mm below the TCP)
CARRY_CLEAR = 0.04           # held-object clearance over obstacles
MAX_TCP_Z = 0.42


@dataclass
class Ctx:
    tcp: np.ndarray                    # measured TCP position
    tcp_cmd: np.ndarray                # TCP of the joint command (FK)
    yaw_cmd: float                     # closing-axis yaw of the command
    gripper: float                     # measured opening
    target: Body
    dest: Body | None
    others: list[Body]
    held: bool
    table_z: float
    rest_z: float
    tip_dir: np.ndarray | None = None


@dataclass
class Command:
    pos: np.ndarray
    yaw: float | None
    grip: float
    speed: float = 0.40                # m/s cap
    note: str = ""
    extra: dict = field(default_factory=dict)


def obstacle_top(ctx: Ctx, exclude: tuple[str, ...] = ()) -> float:
    tops = [b.top for b in ctx.others if b.name not in exclude]
    return max(tops) if tops else ctx.table_z


def route(p: np.ndarray, goal: np.ndarray, travel_z: float, xy_tol: float = 0.01) -> np.ndarray:
    """Up, across at travel_z, then down onto goal."""
    travel_z = min(max(travel_z, goal[2]), MAX_TCP_Z)
    dxy = float(np.linalg.norm(goal[:2] - p[:2]))
    if dxy > xy_tol:
        if p[2] < travel_z - 0.015:
            return np.array([p[0], p[1], travel_z])
        return np.array([goal[0], goal[1], travel_z])
    return goal.copy()


def grasp_yaw(ctx: Ctx) -> tuple[np.ndarray, float | None, float]:
    """Grasp point, the yaw to command (closest symmetric equivalent) and the yaw error."""
    g, yaw, sym = grasp_pose(ctx.target, ctx.table_z)
    if yaw is None:
        return g, None, 0.0
    y = nearest_yaw(yaw, ctx.yaw_cmd, sym)
    return g, y, abs(y - ctx.yaw_cmd)


def reach(ctx: Ctx, grip: float = OPEN, committed: bool = False) -> Command:
    """approach + pregrasp + descend: go over the grasp point at a safe height, align, then drop onto it.
    committed=True (already descending) adds hysteresis so action noise does not bounce between phases."""
    g, yaw, yaw_err = grasp_yaw(ctx)
    travel = max(obstacle_top(ctx) + CLEAR, ctx.target.top + 0.03)
    p = ctx.tcp_cmd
    dxy = float(np.linalg.norm(ctx.tcp[:2] - g[:2]))
    above = ctx.target.top + 0.02
    if committed and dxy < 0.02 and yaw_err < 0.15:
        return Command(g, yaw, grip, speed=0.25, note="descend")
    if dxy > 0.012 or yaw_err > 0.08:
        goal = np.array([g[0], g[1], max(above, g[2])])
        tgt = route(p, goal, travel)
        return Command(tgt, yaw, grip, note="approach")
    if ctx.tcp[2] > above and dxy > 0.004:
        return Command(np.array([g[0], g[1], max(p[2], above)]), yaw, grip, speed=0.15, note="pregrasp")
    return Command(g, yaw, grip, speed=0.25, note="descend")


def grasp(ctx: Ctx) -> Command:
    g, yaw, _ = grasp_yaw(ctx)
    return Command(np.array([g[0], g[1], g[2]]), yaw, CLOSED, speed=0.05, note="grasp")


def lift(ctx: Ctx, height: float) -> Command:
    return Command(np.array([ctx.tcp_cmd[0], ctx.tcp_cmd[1], ctx.rest_z + height + (ctx.tcp[2] - ctx.target.pos[2])]),
                   None, CLOSED, speed=0.30, note="lift")


def carry_and_place(ctx: Ctx) -> Command:
    """carry (transport over the destination at a safe height) then place (lower until the object sits)."""
    d, t = ctx.dest, ctx.target
    off_z = ctx.tcp[2] - t.bottom                       # TCP above the held object's bottom
    off_xy = ctx.tcp[:2] - t.pos[:2]                    # grasp offset in the plane
    goal_xy = d.pos[:2] + off_xy
    if d.kind == "bin":
        place_bottom = d.pos[2] - d.size[2] + 0.006 + 0.012
        clear_top = d.top
    else:
        place_bottom = d.top + 0.004
        clear_top = d.top
    travel = max(obstacle_top(ctx, exclude=(t.name,)), clear_top) + CARRY_CLEAR + off_z
    place_z = place_bottom + off_z
    p = ctx.tcp_cmd
    obj_dxy = float(np.linalg.norm(t.pos[:2] - d.pos[:2]))
    if obj_dxy > 0.008 and p[2] < travel - 0.015 and np.linalg.norm(goal_xy - p[:2]) > 0.01:
        # first lift clear of everything (straight up), then go across
        return Command(np.array([p[0], p[1], min(travel, MAX_TCP_Z)]), None, CLOSED, speed=0.35, note="lift")
    if obj_dxy > 0.006 and t.bottom > d.top + 0.01 + (0.0 if d.kind != "bin" else 0.0):
        tgt = np.array([goal_xy[0], goal_xy[1], max(min(travel, MAX_TCP_Z), place_z)])
        if np.linalg.norm(goal_xy - p[:2]) < 0.012:
            tgt[2] = max(place_z, p[2] - 0.02)
        return Command(tgt, None, CLOSED, speed=0.35, note="carry")
    gap = t.bottom - place_bottom
    if gap > 0.004:
        return Command(np.array([goal_xy[0], goal_xy[1], place_z]), None, CLOSED, speed=0.15, note="place",
                       extra={"gap": gap})
    return Command(np.array([p[0], p[1], p[2]]), None, OPEN, speed=0.0, note="release", extra={"gap": gap})


def release(ctx: Ctx) -> Command:
    return Command(ctx.tcp_cmd.copy(), None, OPEN, speed=0.0, note="release")


def retreat(ctx: Ctx, grip: float = OPEN) -> Command:
    z = min(max(ctx.target.top + 0.10, ctx.tcp_cmd[2]), MAX_TCP_Z)
    return Command(np.array([ctx.tcp_cmd[0], ctx.tcp_cmd[1], z]), None, grip, speed=0.25, note="retreat")


def regrasp(ctx: Ctx) -> Command:
    """After a slip or a missed grasp: open and back off to the pregrasp height above the object."""
    g, yaw, _ = grasp_yaw(ctx)
    up = max(ctx.tcp_cmd[2], ctx.target.top + 0.03)
    return Command(np.array([ctx.tcp_cmd[0], ctx.tcp_cmd[1], min(up, MAX_TCP_Z)]), yaw, OPEN, speed=0.2, note="regrasp")


def tip(ctx: Ctx, pushing: bool) -> tuple[Command, bool]:
    """Approach the cup from the side opposite tip_dir with closed fingers, then push through it."""
    t = ctx.target
    dvec = np.asarray(ctx.tip_dir if ctx.tip_dir is not None else (0.0, -1.0, 0.0), dtype=float)
    r = float(np.max(t.size[:2]))
    z_push = ctx.table_z + 0.055
    start = np.array([t.pos[0] - dvec[0] * (r + 0.045), t.pos[1] - dvec[1] * (r + 0.045), z_push])
    yaw = float(np.arctan2(dvec[1], dvec[0]))
    yaw = nearest_yaw(yaw, ctx.yaw_cmd, 1)
    if not pushing:
        if np.linalg.norm(ctx.tcp - start) < 0.012:
            pushing = True
        else:
            travel = max(obstacle_top(ctx), t.top) + CLEAR
            return Command(route(ctx.tcp_cmd, start, travel, xy_tol=0.008), yaw, CLOSED, note="tip_approach"), pushing
    end = np.array([t.pos[0] + dvec[0] * 0.08, t.pos[1] + dvec[1] * 0.08, z_push])
    return Command(end, yaw, CLOSED, speed=0.20, note="tip_push"), pushing
