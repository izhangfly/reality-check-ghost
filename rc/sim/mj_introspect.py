"""Generic simulator truth from ANY MuJoCo model + data, for the official engine on Saturday.

The scripted expert, the data factory, the flywheel and GT painting need, per step: object poses, sizes and
colours, the task stage, finger contacts, and per-camera segmentation masks of objects and the robot. MockCell
computes these from its own bookkeeping. For rc_engine we only get a MuJoCo model/data and some names, so
this module derives them generically:

  objects      bodies with a free joint outside the robot subtree (or an explicit list)
  sizes        local half-extents from the union of the body's geom AABBs (model.geom_aabb)
  colours      rgba of the body's largest visual geom (material rgba if it has one)
  robot        the world child whose subtree holds the most hinge/slide joints (or an explicit root body)
  fingers      robot bodies whose names match left/right finger words; contacts read from data.contact
  tcp          midpoint of the left and right finger geoms that touch objects (pads), else a named site
  masks        segmentation render per camera: object bodies and "robot"
  goal scene   objects moved to goal poses, rendered and masked, then the state is restored

tests/test_sim_introspect.py checks all of this against MockCell's hand-written truth.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import mujoco
import numpy as np

from rc.oracle.progress import Body, Truth
from rc.oracle.progress import stage as progress_stage

FINGER_RE = re.compile(r"(pad|finger|follower|knuckle|tip|jaw|silicone)", re.I)
LEFT_RE = re.compile(r"left|_l\b|\bl_", re.I)
RIGHT_RE = re.compile(r"right|_r\b|\br_", re.I)


def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


@dataclass
class ObjInfo:
    name: str
    body: int
    qadr: int
    geoms: np.ndarray
    half_extents: np.ndarray
    rgba: np.ndarray


class MjIntrospect:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, object_bodies: list[str] | None = None,
                 robot_root: str | None = None, workspace_radius: float = 1.6):
        self.m, self.d = model, data
        self.workspace_radius = workspace_radius
        m = model
        root = m.body(robot_root).id if robot_root else self._guess_robot_root()
        self.robot_root = root
        self.robot_bodies = {b for b in range(m.nbody) if self._has_ancestor(b, root)}
        self.robot_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot_bodies], int)
        names = {b: m.body(b).name for b in self.robot_bodies}
        fingers = {b for b, n in names.items() if FINGER_RE.search(n.split("/")[-1])}
        self.left_bodies = {b for b in fingers if LEFT_RE.search(names[b].split("/")[-1])}
        self.right_bodies = {b for b in fingers if RIGHT_RE.search(names[b].split("/")[-1])}
        self.objects: dict[str, ObjInfo] = {}
        cand = [m.body(n).id for n in object_bodies] if object_bodies else self._free_bodies()
        for b in cand:
            if b in self.robot_bodies:
                continue
            j = m.body_jntadr[b]
            qadr = int(m.jnt_qposadr[j]) if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else -1
            geoms = np.array([g for g in range(m.ngeom) if self._has_ancestor(m.geom_bodyid[g], b)], int)
            if len(geoms) == 0:
                continue
            self.objects[m.body(b).name] = ObjInfo(m.body(b).name, b, qadr, geoms, self._half_extents(b, geoms),
                                                   self._rgba(geoms))
        self._geom_owner = np.full(m.ngeom + 1, -1)              # geom -> object index (last slot = background)
        self._obj_names = list(self.objects)
        for k, n in enumerate(self._obj_names):
            self._geom_owner[self.objects[n].geoms] = k
        self._is_robot = np.zeros(m.ngeom + 1, bool)
        self._is_robot[self.robot_geoms] = True
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    # ------------------------------------------------------------------ structure
    def _has_ancestor(self, b: int, root: int) -> bool:
        while True:
            if b == root:
                return True
            if b == 0:
                return False
            b = int(self.m.body_parentid[b])

    def _guess_robot_root(self) -> int:
        m = self.m
        best, best_n = -1, -1
        for b in range(1, m.nbody):
            if m.body_parentid[b] != 0:
                continue
            n = sum(1 for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                    and self._has_ancestor(int(m.jnt_bodyid[j]), b))
            if n > best_n:
                best, best_n = b, n
        return best

    def _free_bodies(self) -> list[int]:
        m = self.m
        return [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]

    def _half_extents(self, b: int, geoms: np.ndarray) -> np.ndarray:
        """Union of geom AABBs, expressed in the body frame (geoms of the body itself)."""
        m = self.m
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        col = [g for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]] or list(geoms)
        for g in col:
            if m.geom_bodyid[g] != b:
                continue
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = _quat_mat(m.geom_quat[g])
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
            pts = corners @ R.T + m.geom_pos[g]
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        if not np.all(np.isfinite(lo)):
            return np.array([0.035, 0.035, 0.045])
        return (hi - lo) / 2.0

    def _rgba(self, geoms: np.ndarray) -> np.ndarray:
        m = self.m
        best, best_v = np.array([0.5, 0.5, 0.5, 1.0]), -1.0
        for g in geoms:
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            if rgba[3] <= 0.01:
                continue
            v = float(np.prod(np.maximum(m.geom_aabb[g, 3:], 1e-4)))
            if v > best_v:
                best, best_v = np.asarray(rgba, float).copy(), v
        return best

    # ------------------------------------------------------------------ state
    def table_top(self, default: float = 0.0) -> float:
        """World z of the top of the geom named like "table" (largest one), else `default`."""
        m, d = self.m, self.d
        best, area = None, -1.0
        for g in range(m.ngeom):
            n = m.geom(g).name.lower()
            if "table" in n and "leg" not in n:
                a = float(m.geom_aabb[g, 3] * m.geom_aabb[g, 4])
                if a > area:
                    best, area = g, a
        if best is None:
            return default
        R = d.geom_xmat[best].reshape(3, 3)
        return float(d.geom_xpos[best][2] + np.abs(R[2]) @ m.geom_aabb[best, 3:])

    def in_workspace(self, name: str) -> bool:
        return float(np.linalg.norm(self.d.xpos[self.objects[name].body][:2])) < self.workspace_radius

    def body(self, name: str) -> Body:
        o = self.objects[name]
        return Body(name, self.d.xpos[o.body].copy(), self.d.xquat[o.body].copy(), o.half_extents.copy())

    def finger_contacts(self, name: str) -> tuple[bool, bool]:
        d, m = self.d, self.m
        if d.ncon == 0:
            return False, False
        g = d.contact.geom[: d.ncon]
        ob = self.objects[name].geoms
        a_obj, b_obj = np.isin(g[:, 0], ob), np.isin(g[:, 1], ob)
        other = np.where(a_obj, g[:, 1], np.where(b_obj, g[:, 0], -1))
        bodies = {int(m.geom_bodyid[x]) for x in other if x >= 0}
        return bool(bodies & self.left_bodies), bool(bodies & self.right_bodies)

    def tcp(self, site: str | None = None) -> np.ndarray:
        if site:
            return self.d.site_xpos[self.m.site(site).id].copy()
        pts = []
        for side in (self.left_bodies, self.right_bodies):
            gs = [g for g in self.robot_geoms if self.m.geom_bodyid[g] in side
                  and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
            if gs:
                pts.append(self.d.geom_xpos[gs].mean(0))
        return np.mean(pts, 0) if pts else self.d.xpos[max(self.robot_bodies)].copy()

    def truth(self, family: str, target: str, dest: str | None, gripper: float, gripper_cmd: float,
              rest_z: float, table_z: float = 0.0, tcp_site: str | None = None,
              tip_dir: np.ndarray | None = None) -> Truth:
        lc, rc = self.finger_contacts(target)
        return Truth(family=family, tcp=self.tcp(tcp_site), gripper=gripper, gripper_cmd=gripper_cmd,
                     target=self.body(target), target_rest_z=rest_z, left_contact=lc, right_contact=rc,
                     dest=self.body(dest) if dest else None, tip_dir=tip_dir, table_z=table_z)

    def stage(self, truth: Truth, success_latched: bool = False) -> tuple[str, int]:
        return progress_stage(truth, success_latched=success_latched)

    # ------------------------------------------------------------------ rendering
    def _renderer(self, h: int, w: int) -> mujoco.Renderer:
        key = (h, w)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.m, h, w)
        return self._renderers[key]

    def masks(self, cams: dict[str, int | str], h: int, w: int, names: list[str] | None = None) -> dict:
        """cams: our camera name -> MuJoCo camera id or name. Returns cam -> {object name: HxW bool, "robot": ...}."""
        r = self._renderer(h, w)
        names = names or [n for n in self._obj_names if self.in_workspace(n)]
        out = {}
        r.enable_segmentation_rendering()
        try:
            for cam, cid in cams.items():
                r.update_scene(self.d, camera=cid)
                seg = r.render()
                ids, types = seg[..., 0], seg[..., 1]
                geom = np.where((ids >= 0) & (types == int(mujoco.mjtObj.mjOBJ_GEOM)), ids, self.m.ngeom)
                owner = self._geom_owner[geom]
                cm = {n: owner == self._obj_names.index(n) for n in names}
                cm["robot"] = self._is_robot[geom]
                out[cam] = cm
        finally:
            r.disable_segmentation_rendering()
        return out

    def goal_scene(self, goal: dict[str, tuple], cams: dict[str, int | str], h: int, w: int,
                   render_rgb: bool = True) -> tuple[dict, dict]:
        """Move objects to goal poses {name: (pos, quat wxyz)}, render RGB + masks, restore. Returns
        ({cam: rgb}, {"goal_<cam>": masks})."""
        m, d = self.m, self.d
        saved = d.qpos.copy()
        try:
            for n, (pos, quat) in goal.items():
                a = self.objects[n].qadr
                if a < 0:
                    continue
                d.qpos[a:a + 3] = pos
                d.qpos[a + 3:a + 7] = quat
            mujoco.mj_forward(m, d)
            rgb = {}
            if render_rgb:
                r = self._renderer(h, w)
                for cam, cid in cams.items():
                    r.update_scene(d, camera=cid)
                    rgb[cam] = r.render().copy()
            masks = {f"goal_{c}": v for c, v in self.masks(cams, h, w).items()}
        finally:
            d.qpos[:] = saved
            mujoco.mj_forward(m, d)
        return rgb, masks

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
