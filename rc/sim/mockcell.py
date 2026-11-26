"""MockCell: a MuJoCo stand-in for the private rc_engine, implementing rc.common.types.EnvAdapter.

Control: 20 Hz joint-delta on a joint COMMAND vector (servoj-like stiff tracking with velocity
feed-forward and gravity compensation), absolute gripper opening command 0 (closed) .. 1 (open).
"""
from __future__ import annotations

import io
import pickle
from collections import deque
from dataclasses import asdict

import mujoco
import numpy as np

from rc.common.types import (CAMERAS, DT, EPISODE_STEPS, HOME_Q, MAX_JOINT_DELTA, STAGES, THIRD_PERSON,
                             DRConfig, JointDelta, ObjectState, Privileged, Proprio, SimObs, StepResult, TaskSpec)
from rc.oracle import progress
from rc.oracle.progress import Body, Truth
from rc.sim import scene, tasks

CAM_MJ = {"overhead": "overhead", "left": "left", "right": "right", "wrist": "gripper/wrist"}
N_SUB = int(round(DT / scene.TIMESTEP))
GRIP_FULL_STROKE_S = 0.5            # seconds for a full open<->close at gripper_speed 1.0
SUCCESS_HOLD = 3                     # consecutive steps the success predicate must hold
DONE_AFTER_SUCCESS = 10
SLIP_FRICTION = 0.001             # grip squeezes ~100 N, so friction must be ~0 to drop
SLIP_STEPS = 8


class MockCell:
    """EnvAdapter for the MockCell scene. One model holds every object; tasks activate a subset."""

    episode_length = EPISODE_STEPS

    def __init__(self, width: int = 320, height: int = 240, cameras: tuple[str, ...] = CAMERAS,
                 slip_prob: float = 0.0, shadows: bool = False, render: bool = True):
        self.width, self.height = int(width), int(height)
        self.cameras = tuple(cameras)
        self.slip_prob = float(slip_prob)
        self.render_enabled = render
        self.model = scene.build_model(shadows=shadows)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._renderer = None
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(f"{j}_joint").id] for j in
                                  ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")])
        self.arm_dadr = np.array([m.jnt_dofadr[m.joint(f"{j}_joint").id] for j in
                                  ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")])
        self.jnt_lo = m.jnt_range[:6, 0].copy()
        self.jnt_hi = m.jnt_range[:6, 1].copy()
        self.kp = np.array(scene.ARM_KP)
        self.kv = np.array(scene.ARM_KV)
        self.grip_act = m.actuator("gripper/fingers_actuator").id
        self.driver_qadr = m.jnt_qposadr[m.joint("gripper/right_driver_joint").id]
        self.tcp_site = m.site("gripper/tcp").id          # fingertip pinch point (oracle, stages)
        self.palm_site = m.site("gripper/palm").id        # judged ee_pos / ee_quat frame
        self.cam_ids = {c: m.camera(CAM_MJ[c]).id for c in CAMERAS}
        self.default_cam = {c: (m.cam_pos[i].copy(), m.cam_quat[i].copy(), float(m.cam_fovy[i]))
                            for c, i in self.cam_ids.items()}
        self.key_light = m.light("key").id
        self.default_light = (m.light_diffuse.copy(), m.light_dir.copy(), m.light_specular.copy())
        self.default_headlight = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
        self.table_geom = m.geom("table").id
        self.default_table = (m.geom_pos[self.table_geom].copy(), m.geom_rgba[self.table_geom].copy())

        robot_root = m.body("base").id
        self.robot_geoms = np.array([g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root])
        finger_left = {m.body(f"gripper/left_{p}").id for p in ("pad", "follower", "silicone_pad", "driver", "coupler", "spring_link")}
        finger_right = {m.body(f"gripper/right_{p}").id for p in ("pad", "follower", "silicone_pad", "driver", "coupler", "spring_link")}
        self.left_bodies, self.right_bodies = finger_left, finger_right
        # slip injection lowers friction on every finger collision geom (contacts use max() unless priority)
        self.pad_geoms = np.array([g for g in self.robot_geoms if m.geom_contype[g] or m.geom_conaffinity[g]
                                   if m.body(m.geom_bodyid[g]).name.startswith("gripper/")])
        self.default_pad_friction = m.geom_friction[self.pad_geoms].copy()

        self.obj = {}
        for i, o in enumerate(scene.OBJECTS):
            b = m.body(o.name).id
            j = m.joint(o.name + "/joint").id
            geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == b])
            self.obj[o.name] = {
                "def": o, "body": b, "qadr": m.jnt_qposadr[j], "dadr": m.jnt_dofadr[j], "geoms": geoms,
                "contype": m.geom_contype[geoms].copy(), "conaff": m.geom_conaffinity[geoms].copy(),
                "group": m.geom_group[geoms].copy(), "rgba": m.geom_rgba[geoms].copy(),
                "friction": m.geom_friction[geoms].copy(), "park": np.array([-2.0 - 0.3 * i, 0.0, scene.PARK_Z]),
            }
        self.geom_obj = np.full(m.ngeom, -1)
        self.obj_names = [o.name for o in scene.OBJECTS]
        for k, n in enumerate(self.obj_names):
            self.geom_obj[self.obj[n]["geoms"]] = k
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.ep: tasks.Episode | None = None
        self._obs_cache: SimObs | None = None
        self._mask_cache: tuple | None = None
        self._epoch = 0
        self._open_driver, self._closed_driver = self._measure_driver_range()

    # ------------------------------------------------------------------------- helpers
    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _measure_driver_range(self) -> tuple[float, float]:
        d = self.data
        vals = []
        for ctrl in (0.0, 255.0):
            mujoco.mj_resetData(self.model, d)
            d.qpos[self.arm_qadr] = HOME_Q
            self._park_all()
            d.ctrl[:6] = HOME_Q
            d.ctrl[self.grip_act] = ctrl
            for _ in range(600):
                mujoco.mj_step(self.model, d)
            vals.append(float(d.qpos[self.driver_qadr]))
        mujoco.mj_resetData(self.model, d)
        return vals[0], max(vals[1], vals[0] + 0.3)

    def _park_all(self) -> None:
        for n in self.obj_names:
            self._set_active(n, False)

    def _set_active(self, name: str, active: bool) -> None:
        m, d, o = self.model, self.data, self.obj[name]
        g = o["geoms"]
        if active:
            m.geom_contype[g] = o["contype"]
            m.geom_conaffinity[g] = o["conaff"]
            m.geom_group[g] = o["group"]
            m.body_gravcomp[o["body"]] = 0.0
        else:
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
            m.geom_group[g] = scene.HIDDEN_GROUP
            m.body_gravcomp[o["body"]] = 1.0
            a = o["qadr"]
            d.qpos[a:a + 3] = o["park"]
            d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
            d.qvel[o["dadr"]:o["dadr"] + 6] = 0

    def _apply_episode_model(self, ep: tasks.Episode) -> None:
        """Model-level DR and activation (also re-applied on restore)."""
        m = self.model
        p = ep.params
        diff, ldir, spec = self.default_light
        m.light_diffuse[:] = diff
        m.light_dir[:] = ldir
        m.light_specular[:] = spec
        k = self.key_light
        m.light_diffuse[k] = np.clip(diff[k] * p["light_scale"] * np.asarray(p["light_tint"]), 0, 1)
        nd = ldir[k] + np.array([*p["light_dir"], 0.0])
        m.light_dir[k] = nd / np.linalg.norm(nd)
        amb, hdiff = self.default_headlight
        m.vis.headlight.ambient[:] = np.clip(amb * p["ambient_scale"], 0, 1)
        m.vis.headlight.diffuse[:] = np.clip(hdiff * p["ambient_scale"], 0, 1)
        tpos, trgba = self.default_table
        m.geom_pos[self.table_geom] = tpos + np.array([0, 0, p["table_dz"]])   # ep.table_z = TABLE_TOP + dz
        m.geom_rgba[self.table_geom, :3] = np.clip(trgba[:3] + np.asarray(p["table_rgb"]), 0, 1)
        m.geom_friction[self.table_geom, 0] = 1.0 * p["table_friction"]
        for c, i in self.cam_ids.items():
            pos, quat, fovy = self.default_cam[c]
            cp = p["cam"][c]
            m.cam_pos[i] = pos + np.asarray(cp["dpos"])
            dq = tasks._axis_angle_quat(cp["axis"], cp["angle"])
            q = tasks._quat_mul(quat, dq)
            m.cam_quat[i] = q / np.linalg.norm(q)
            m.cam_fovy[i] = fovy * cp["fov"]
        for n in self.obj_names:
            o = self.obj[n]
            m.geom_rgba[o["geoms"], :3] = np.clip(o["rgba"][:, :3] + np.asarray(p["object_rgb"][n]), 0, 1)
            m.geom_friction[o["geoms"], 0] = o["friction"][:, 0] * p["friction"][n]
        m.geom_friction[self.pad_geoms] = self.default_pad_friction
        active = set(ep.active)
        for n in self.obj_names:
            if n in active:
                o = self.obj[n]
                g = o["geoms"]
                m.geom_contype[g] = o["contype"]
                m.geom_conaffinity[g] = o["conaff"]
                m.geom_group[g] = o["group"]
                m.body_gravcomp[o["body"]] = 0.0
            else:
                self._set_active(n, False)

    def _set_pose(self, name: str, pos, quat) -> None:
        a = self.obj[name]["qadr"]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        self.data.qvel[self.obj[name]["dadr"]:self.obj[name]["dadr"] + 6] = 0

    def _get_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        a = self.obj[name]["qadr"]
        return self.data.qpos[a:a + 3].copy(), self.data.qpos[a + 3:a + 7].copy()

    def _body(self, name: str) -> Body:
        pos, quat = self._get_pose(name)
        return Body(name, pos, quat, scene.OBJ_BY_NAME[name].half_extents)

    def _gripper_opening(self) -> float:
        q = self.data.qpos[self.driver_qadr]
        return float(np.clip((self._closed_driver - q) / (self._closed_driver - self._open_driver), 0.0, 1.0))

    def _finger_contacts(self, name: str) -> tuple[bool, bool]:
        d, m = self.data, self.model
        n = d.ncon
        if n == 0:
            return False, False
        geoms = d.contact.geom[:n]
        tb = self.obj[name]["body"]
        b1 = m.geom_bodyid[geoms[:, 0]]
        b2 = m.geom_bodyid[geoms[:, 1]]
        other = np.where(b1 == tb, b2, np.where(b2 == tb, b1, -1))
        other = other[other >= 0]
        left = any(int(b) in self.left_bodies for b in other)
        right = any(int(b) in self.right_bodies for b in other)
        return left, right

    def truth(self) -> Truth:
        ep = self.ep
        spec = ep.spec
        lc, rc = self._finger_contacts(spec.target)
        return Truth(
            family=spec.family, tcp=self.data.site_xpos[self.tcp_site].copy(), gripper=self._gripper_opening(),
            gripper_cmd=self.grip_cmd, target=self._body(spec.target), target_rest_z=self.rest_z,
            left_contact=lc, right_contact=rc, dest=self._body(spec.destination) if spec.destination else None,
            tip_dir=np.asarray(ep.tip_dir) if ep.tip_dir else None, table_z=ep.table_z,
        )

    # ------------------------------------------------------------------------- EnvAdapter
    def reset(self, task_id: str, seed: int, dr: DRConfig | None = None) -> SimObs:
        dr = dr or DRConfig()
        slip = getattr(dr, "slip", None)
        ep, rng = tasks.make_episode(task_id, seed, dr, self.slip_prob if slip is None else float(slip))
        self.ep = ep
        self.dr = dr
        self.rng = rng
        self.noise_key = [int(seed), int(dr.seed)]
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self._apply_episode_model(ep)
        d.qpos[self.arm_qadr] = HOME_Q
        for n, (pos, quat) in ep.poses.items():
            self._set_pose(n, pos, quat)
        self.q_cmd = np.array(HOME_Q, dtype=float)
        self.q_prev = self.q_cmd.copy()
        self.grip_cmd = 1.0
        self.grip_ctrl = 0.0
        d.ctrl[:6] = self.q_cmd
        d.ctrl[self.grip_act] = self.grip_ctrl
        for _ in range(60):                       # settle contacts (0.12 s, not counted as steps)
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.queue: deque = deque(JointDelta((0.0,) * 6, 1.0) for _ in range(max(int(dr.action_latency_steps), 0)))
        self.steps = 0
        self.success_run = 0
        self.success_step: int | None = None
        self.slip_state = {"armed": ep.slip_armed, "active": 0, "fired": False}
        self.rest_z = float(self._get_pose(ep.spec.target)[0][2])
        self._obs_cache = None
        self._epoch += 1
        self.goal_images = self._render_goal_images() if self.render_enabled else {}
        return self.observe()

    def step(self, action: JointDelta) -> StepResult:
        if self.ep is None:
            raise RuntimeError("reset() first")
        a = action.clipped()
        self.queue.append(a)
        applied = self.queue.popleft()
        m, d = self.model, self.data
        self.q_prev = self.q_cmd.copy()
        self.q_cmd = np.clip(self.q_cmd + np.asarray(applied.values), self.jnt_lo, self.jnt_hi)
        self.grip_cmd = float(applied.gripper)
        vel = (self.q_cmd - self.q_prev) / DT
        ff = self.kv / self.kp * vel
        grip_target = 255.0 * (1.0 - self.grip_cmd)
        rate = 255.0 * scene.TIMESTEP / GRIP_FULL_STROKE_S * max(float(self.dr.gripper_speed), 1e-3)
        for i in range(N_SUB):
            alpha = (i + 1) / N_SUB
            d.ctrl[:6] = self.q_prev + alpha * (self.q_cmd - self.q_prev) + ff
            self.grip_ctrl += float(np.clip(grip_target - self.grip_ctrl, -rate, rate))
            d.ctrl[self.grip_act] = self.grip_ctrl
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)                   # derived quantities consistent with the new qpos
        self.steps += 1
        t = self.truth()
        self._update_slip(t)
        ok = progress.success(t)
        self.success_run = self.success_run + 1 if ok else 0
        if self.success_step is None and self.success_run >= SUCCESS_HOLD:
            self.success_step = self.steps
        success = self.success_step is not None
        done = self.steps >= self.episode_length or (success and self.steps >= self.success_step + DONE_AFTER_SUCCESS)
        self._obs_cache = None
        obs = self.observe()
        st, si = progress.stage(t, self.ep.spec.stages, success)
        info = {"stage": st, "stage_index": si, "applied": applied, "held": t.held,
                "slipping": bool(self.slip_state["active"] > 0)}
        return StepResult(obs=obs, success=success, done=done, info=info)

    def _update_slip(self, t: Truth) -> None:
        s = self.slip_state
        m = self.model
        if s["active"] > 0:
            s["active"] -= 1
            if s["active"] == 0:
                m.geom_friction[self.pad_geoms] = self.default_pad_friction
                tg = self.obj[self.ep.spec.target]["geoms"]
                m.geom_friction[tg, 0] = self.obj[self.ep.spec.target]["friction"][:, 0] * self.ep.params["friction"][self.ep.spec.target]
            return
        if s["armed"] and not s["fired"] and t.held and (t.target.pos[2] - self.rest_z) > self.ep.slip_height:
            s["fired"] = True
            s["active"] = SLIP_STEPS
            m.geom_friction[self.pad_geoms, 0] = SLIP_FRICTION
            m.geom_friction[self.obj[self.ep.spec.target]["geoms"], 0] = SLIP_FRICTION

    def joint_command(self) -> np.ndarray:
        """Policy-side joint command: q_cmd plus deltas still waiting in the latency queue.
        Equals the applied q_cmd when action_latency_steps == 0."""
        q = self.q_cmd.copy()
        for a in self.queue:
            q = np.clip(q + np.asarray(a.values), self.jnt_lo, self.jnt_hi)
        return q

    def applied_command(self) -> np.ndarray:
        return self.q_cmd.copy()

    def proprio(self) -> Proprio:
        d = self.data
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.site_xmat[self.palm_site])
        return Proprio(joint_pos=d.qpos[self.arm_qadr].copy(), joint_vel=d.qvel[self.arm_dadr].copy(),
                       gripper=self._gripper_opening(), ee_pos=d.site_xpos[self.palm_site].copy(), ee_quat=q)

    def observe(self) -> SimObs:
        if self._obs_cache is not None:
            return self._obs_cache
        images = self._render_all() if self.render_enabled else {}
        obs = SimObs(task_id=self.ep.task_id, step=self.steps, instruction=self.ep.spec.instruction,
                     images=images, proprio=self.proprio(), goal_images=self.goal_images)
        self._obs_cache = obs
        return obs

    # ------------------------------------------------------------------------- rendering
    def _post(self, img: np.ndarray, salt: int = 0) -> np.ndarray:
        std = self.ep.params["noise_std"]
        if std > 0:
            rng = np.random.default_rng([*self.noise_key, self.steps, salt])
            noise = rng.standard_normal(img.shape, dtype=np.float32)
            noise *= std
            noise += img
            img = np.clip(noise, 0, 255, out=noise).astype(np.uint8)
        q = int(self.dr.jpeg_quality)
        if q < 100:
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=q)
            img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return img

    def _render(self, cam: str) -> np.ndarray:
        r = self.renderer
        r.update_scene(self.data, self.cam_ids[cam])
        return r.render().copy()

    def _render_all(self) -> dict[str, np.ndarray]:
        return {c: self._post(self._render(c), k) for k, c in enumerate(self.cameras)}

    def _render_goal_images(self) -> dict[str, np.ndarray]:
        saved = self.data.qpos.copy()
        for n, (pos, quat) in self.ep.goal.items():
            a = self.obj[n]["qadr"]
            self.data.qpos[a:a + 3] = pos
            self.data.qpos[a + 3:a + 7] = quat
        mujoco.mj_forward(self.model, self.data)
        out = {c: self._post(self._render(c), 100 + k) for k, c in enumerate(THIRD_PERSON) if c in self.cameras}
        self.data.qpos[:] = saved
        mujoco.mj_forward(self.model, self.data)
        return out

    def render_segmentation(self, cam: str) -> np.ndarray:
        r = self.renderer
        r.enable_segmentation_rendering()
        try:
            r.update_scene(self.data, self.cam_ids[cam])
            seg = r.render()[:, :, 0].copy()
        finally:
            r.disable_segmentation_rendering()
        return seg

    def masks(self, cams: tuple[str, ...] | None = None) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        geom_is_robot = np.zeros(self.model.ngeom + 1, dtype=bool)
        geom_is_robot[self.robot_geoms] = True
        for c in cams or self.cameras:
            seg = self.render_segmentation(c)
            valid = seg >= 0
            ids = np.where(valid, seg, self.model.ngeom)
            objk = np.full(self.model.ngeom + 1, -1)
            objk[:-1] = self.geom_obj
            ok = objk[ids]
            cm = {}
            for n in self.ep.active:
                cm[n] = ok == self.obj_names.index(n)
            cm["robot"] = geom_is_robot[ids] & valid
            out[c] = cm
        return out

    def goal_masks(self, cams: tuple[str, ...] | None = None) -> dict[str, dict[str, np.ndarray]]:
        """Masks of the goal scene (objects at their goal poses, robot where it is now), matching the goal
        images. Keyed "goal_<cam>" per the perception convention (Privileged.masks["goal_overhead"])."""
        cams = tuple(c for c in (cams or THIRD_PERSON) if c in self.cameras)
        saved = self.data.qpos.copy()
        try:
            for n, (pos, quat) in self.ep.goal.items():
                a = self.obj[n]["qadr"]
                self.data.qpos[a:a + 3] = pos
                self.data.qpos[a + 3:a + 7] = quat
            mujoco.mj_forward(self.model, self.data)
            m = self.masks(cams)
        finally:
            self.data.qpos[:] = saved
            mujoco.mj_forward(self.model, self.data)
        return {f"goal_{c}": v for c, v in m.items()}

    def _cached_masks(self) -> dict:
        key = (self._epoch, self.steps)
        if self._mask_cache is None or self._mask_cache[0] != key:
            self._mask_cache = (key, self.masks())
        return self._mask_cache[1]

    def camera_params(self) -> dict[str, dict]:
        """K (3x3) and T_world_cam (4x4, OpenCV convention: x right, y down, z forward)."""
        m, d = self.model, self.data
        out = {}
        for c in self.cameras:
            i = self.cam_ids[c]
            fovy = np.radians(m.cam_fovy[i])
            fy = 0.5 * self.height / np.tan(fovy / 2)
            K = np.array([[fy, 0, (self.width - 1) / 2], [0, fy, (self.height - 1) / 2], [0, 0, 1.0]])
            R = d.cam_xmat[i].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = d.cam_xpos[i]
            out[c] = {"K": K, "T_world_cam": T, "w": self.width, "h": self.height, "convention": "opencv"}
        return out

    def privileged(self, masks: bool = True) -> Privileged:
        """Sim truth. masks=False skips the segmentation renders (the oracle uses that); masks are cached
        per step, so repeated calls within one step render once."""
        t = self.truth()
        st, si = progress.stage(t, self.ep.spec.stages, self.success_step is not None)
        objects = {}
        for n in self.ep.active:
            pos, quat = self._get_pose(n)
            o = scene.OBJ_BY_NAME[n]
            rgba = self.model.geom_rgba[self.obj[n]["geoms"][0], :3]
            objects[n] = ObjectState(n, pos, quat, o.half_extents.copy(), tuple(float(x) for x in rgba))
        goal = {n: ObjectState(n, np.asarray(p), np.asarray(q), scene.OBJ_BY_NAME[n].half_extents.copy())
                for n, (p, q) in self.ep.goal.items()}
        priv = Privileged(objects=objects, spec=self.ep.spec, stage=st, stage_index=si,
                          masks=self._cached_masks() if (masks and self.render_enabled) else {},
                          goal_poses=goal, cameras=self.camera_params())
        priv.extra = {
            "target_rest_z": self.rest_z, "tip_dir": self.ep.tip_dir, "table_z": self.ep.table_z,
            "step": self.steps, "success": self.success_step is not None, "slip_fired": self.slip_state["fired"],
            "robot": {
                "q_cmd": self.joint_command(), "q_applied": self.q_cmd.copy(),
                "joint_pos": self.data.qpos[self.arm_qadr].copy(),
                "tcp_pos": t.tcp, "tcp_mat": self.data.site_xmat[self.tcp_site].reshape(3, 3).copy(),
                "palm_pos": self.data.site_xpos[self.palm_site].copy(),
                "gripper": t.gripper, "gripper_cmd": self.grip_cmd, "held": t.held,
                "left_contact": t.left_contact, "right_contact": t.right_contact,
            },
        }
        return priv

    # ------------------------------------------------------------------------- snapshot
    def snapshot(self) -> bytes:
        m, d = self.model, self.data
        state = np.empty(mujoco.mj_stateSize(m, self._state_spec))
        mujoco.mj_getState(m, d, state, self._state_spec)
        blob = {
            "v": 1, "state": state, "q_cmd": self.q_cmd, "q_prev": self.q_prev, "grip_cmd": self.grip_cmd,
            "grip_ctrl": self.grip_ctrl, "queue": [(a.values, a.gripper) for a in self.queue],
            "steps": self.steps, "success_run": self.success_run, "success_step": self.success_step,
            "slip_state": dict(self.slip_state), "rest_z": self.rest_z,
            "rng": self.rng.bit_generator.state, "noise_key": list(self.noise_key),
            "ep": self.ep, "dr": asdict(self.dr), "goal_images": self.goal_images,
            "pad_friction": m.geom_friction[self.pad_geoms].copy(),
            "target_friction": m.geom_friction[self.obj[self.ep.spec.target]["geoms"]].copy(),
        }
        return pickle.dumps(blob, protocol=pickle.HIGHEST_PROTOCOL)

    def restore(self, blob: bytes) -> None:
        b = pickle.loads(blob)
        m, d = self.model, self.data
        self.ep = b["ep"]
        self.dr = DRConfig(**b["dr"])
        mujoco.mj_resetData(m, d)
        self._apply_episode_model(self.ep)
        m.geom_friction[self.pad_geoms] = b["pad_friction"]
        m.geom_friction[self.obj[self.ep.spec.target]["geoms"]] = b["target_friction"]
        mujoco.mj_setState(m, d, b["state"], self._state_spec)
        mujoco.mj_forward(m, d)
        mujoco.mj_setState(m, d, b["state"], self._state_spec)   # forward may touch warmstart; reset it
        self.q_cmd = np.array(b["q_cmd"])
        self.q_prev = np.array(b["q_prev"])
        self.grip_cmd = b["grip_cmd"]
        self.grip_ctrl = b["grip_ctrl"]
        self.queue = deque(JointDelta(tuple(v), g) for v, g in b["queue"])
        self.steps = b["steps"]
        self.success_run = b["success_run"]
        self.success_step = b["success_step"]
        self.slip_state = dict(b["slip_state"])
        self.rest_z = b["rest_z"]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = b["rng"]
        self.noise_key = list(b["noise_key"])
        self.goal_images = b["goal_images"]
        self._obs_cache = None
        self._epoch += 1
