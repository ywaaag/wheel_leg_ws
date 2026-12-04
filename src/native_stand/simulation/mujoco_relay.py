"""MuJoCo physical I/O for the common live relay policy and V4 execution.

No second control loop: RelayPlayer.step and playback.run_loop own all ticks.
"""

import ctypes as C
import ctypes.util
import os
from types import SimpleNamespace

import numpy as np
import torch

from native_stand.artifacts.io import read_json
from native_stand.tasks.jump import relay
from native_stand.tasks.jump.geometry import CHANNELS, ClosedChain
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import encode_frame, encode_task

from .jump_cuda_control import CudaControl
from .jump_relay_execution import RelayDrive
from .jump_shared_c import Frame, Input
from .playback import Controls
from .relay_diagnostic import FLAT_CONTACT_SOLVER, FLAT_RECONTACT_SOLVER, FLAT_RELAY_SOLVERS
from .relay_playback import RelayPlayer


class HostControl:
    """The same stateless firmware op5 and ABI, on CPU with no CUDA allocation."""

    def __init__(self, host, output, device):
        if torch.device(device).type != "cpu":
            raise ValueError("Host relay execution requires CPU")
        self.host, self.device, self.n = host, torch.device(device), host.n
        self.inputs = torch.zeros((host.n, C.sizeof(Input) // 4), dtype=torch.int32)
        self.frames = torch.from_numpy(
            np.frombuffer(host.frames, dtype=np.int32).reshape(host.n, -1)
        )
        self.rc = torch.zeros(host.n, dtype=torch.int32)

    def set_input(self, name, value):
        CudaControl.write(self.inputs, Input, name, value)

    def launch(self, op, tick=0):
        if op != 5:
            raise ValueError("Relay host adapter exposes only stateless motor op5, never ABI4 FSM")
        for row in range(self.n):
            packet = self.host.inputs[row]
            C.memmove(C.byref(packet), self.inputs[row].numpy().ctypes.data, C.sizeof(Input))
            frame = self.host.frames[row]
            C.memset(C.byref(frame), 0, C.sizeof(Frame))
            self.rc[row] = self.host.lib.RLJumpMotorCommand(
                C.byref(packet), packet.upstream_target, C.byref(frame)
            )


class HostRelayDrive(RelayDrive):
    """Keep the shared V4 algorithm; use fixed, contiguous six-channel CPU gathers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._paired_columns = self.columns.flatten().contiguous()

    def pair(self, v):
        return v.index_select(1, self._paired_columns).reshape(-1, 2) * self.sign

    def unpair(self, v):
        paired = (v * self.sign).reshape(self.n, 4)
        return v.new_zeros(self.n, 6).index_copy_(1, self._paired_columns, paired)


def _contact_geoms(model, bodies):
    enabled = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    return np.flatnonzero(enabled & np.isin(model.geom_bodyid, bodies))


def _pack_measurement(qpos, velocity, comv, gravity, omega, length, normal, clearance, ground):
    # Every sample owns its memory. The views can safely feed asynchronous readback
    # or survive the next engine tick without retaining a view of mjData.
    frame = np.empty((1, 31), dtype=np.float32)
    row = frame[0]
    row[0] = ground
    row[1:4] = qpos[:3]
    row[4:8] = qpos[[4, 5, 6, 3]]
    row[8:11] = velocity[3:]
    row[11:14] = velocity[:3]
    row[14:17], row[17:20], row[20:23] = comv, gravity, omega
    row[23:25] = (
        np.arctan2(gravity[2], -gravity[1]),
        np.arctan2(gravity[0], -gravity[1]),
    )
    row[25:27], row[27:29], row[29:31] = length, normal, clearance
    ground_z, root, comv, gravity, omega, tilt, length, normal, clearance = torch.from_numpy(
        frame
    ).split((1, 13, 3, 3, 3, 2, 2, 2, 2), dim=1)
    return dict(
        ground_z=ground_z[:, 0],
        root=root,
        COMv=comv,
        gravity=gravity,
        omega=omega,
        tilt=tilt,
        length=length,
        normal=normal,
        clearance=clearance,
    )


def _relay_contact_solver(m, refs, profile, guides, knees):
    from mujoco import mjtCone

    from native_stand.students.mujoco_solver import apply, readback

    adjusted = profile in ("relay_contact_stop_guard_v1", *FLAT_RELAY_SOLVERS)
    base = "closure_contact_tight_v1"
    solver = apply(m, refs, base if adjusted else profile)
    if not adjusted:
        return solver
    wheels = refs["wheel_geoms"]
    if profile == FLAT_RECONTACT_SOLVER:
        # Cylinder contact must engage before a single closed-chain motion
        # steps through it; leave the guide clearance and stop angles authored.
        m.geom_margin[wheels] = 0.002
        m.geom_solref[np.r_[refs["ground"], wheels]] = [0.002, 1.2]
        delta = dict(
            main_wheel_margin_m=0.002,
            ground_and_main_wheel_solref=[0.002, 1.2],
            knee_stop_solref_s=0.002,
        )
    else:
        margin = 0.0005 if profile == FLAT_CONTACT_SOLVER else 0.004
        m.geom_margin[np.r_[wheels, guides]] = margin
        delta = dict(main_and_guide_margin_m=margin, knee_stop_solref_s=0.002)
    m.jnt_solref[knees] = [0.002, 1.0]
    if profile in FLAT_RELAY_SOLVERS:
        m.jnt_solimp[knees] = [0.999, 0.9999, 0.0001, 0.5, 2.0]
    if profile == FLAT_CONTACT_SOLVER:
        m.opt.cone = mjtCone.mjCONE_ELLIPTIC
    solver.update(
        version=profile,
        base=base,
        effective=readback(m, refs),
        explicit_delta=delta,
        physical_equivalence=False,
    )
    return solver


class MujocoWorld:
    """Existing USD-derived plant with actual measurements and one effort step."""

    device = "cpu"
    num_envs = 1

    def __init__(self, prepared, motion, folder):
        import mujoco

        from .jump_build import build
        from .mujoco_model import model_from_description
        from .scenes import SceneConfig

        self.mj = mujoco
        self.job = prepared.job
        self.jump_ms = prepared.timing["jump_ms"]
        self.diagnostic = bool(prepared.assets.get("relay_diagnostic"))
        profile = prepared.assets["solver_profile"]
        self.motion = motion.actor
        self.decoder = ActionDecoder.from_contract(motion.spec.output_contract)
        refs = prepared.assets["bindings"]
        description = read_json(refs["description"]["path"])
        springs = read_json(refs["spring_geometry"]["path"])["springs"]
        mechanics = read_json(refs["mechanics"]["path"])["mechanics"]
        fit = read_json(refs["V4"]["path"])
        self.geometry = ClosedChain(description, springs)
        self.pose = self.geometry.solve(0.28)
        self.terrain = None
        if prepared.assets.get("arena_scene"):
            from .rmuc_scene import Arena

            self.terrain = Arena(prepared.assets["arena_scene"])
            self.motion_height_bounds = self.decoder.center.height_range_m
        self.model, self.refs = model_from_description(
            description,
            physical_probe=True,
            V4_contract=fit,
            mechanics=mechanics,
            motor_caps=list(self.job.control.effort_limits_nm),
            terrain=self.terrain,
            scene=SceneConfig(),
            visual_asset=refs["asset"] if prepared.assets.get("robot_visuals") == "cad" else None,
            self_collision=not (self.diagnostic or profile in FLAT_RELAY_SOLVERS),
        )
        self.data = mujoco.MjData(self.model)
        self.loop_sites = np.asarray(
            [
                [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"loop{i}{end}")
                    for end in ("a", "b")
                ]
                for i in range(self.model.neq)
            ],
            dtype=np.intp,
        ).reshape(-1, 2)
        self.loop_sites = self.loop_sites[(self.loop_sites >= 0).all(axis=1)]
        self.root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        self.ids = np.array([self.refs[n] for n in CHANNELS])
        self.qids = self.model.jnt_qposadr[self.ids]
        self.vids = self.model.jnt_dofadr[self.ids]
        self.aids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n + "_motor")
                for n in CHANNELS
            ]
        )
        self.wheels = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, s + "_wheel")
            for s in ("left", "right")
        ]
        self.body_ids = np.arange(1, self.model.nbody)
        self.body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in self.body_ids
        ]
        self.robot = SimpleNamespace(body_names=self.body_names)
        self.wheel_geoms = [_contact_geoms(self.model, [body]) for body in self.wheels]
        self.knees = {
            name: self.refs[name]
            for name in prepared.assets["relay_packet"]["execution"]["mechanical_stops"][
                "joint_limits_rad"
            ]
        }
        guide_bodies = [
            i
            for i, name in zip(self.body_ids, self.body_names, strict=True)
            if name.startswith("guide_wheel_")
        ]
        self.guide_geoms = _contact_geoms(self.model, guide_bodies)
        self.hips = [
            np.asarray(
                next(j for j in description["joints"] if j["name"] == s + "_hip_pitch")[
                    "frame0_local_position"
                ]
            )
            for s in ("left", "right")
        ]
        self.ground_ids = (
            self.terrain.ground_ids
            if self.terrain
            else [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")]
        )
        self.solver_refs = dict(
            ground=self.ground_ids, wheel_geoms=np.concatenate(self.wheel_geoms)
        )
        self.solver = _relay_contact_solver(
            self.model,
            self.solver_refs,
            profile,
            self.guide_geoms,
            list(self.knees.values()),
        )

        self.physical_contract = dict(
            backend="mujoco",
            solver=self.solver,
            source_reference="Isaac Plane TGS128/8",
            differences=prepared.assets["backend_differences"],
            effort_caps_nm=list(self.job.control.effort_limits_nm),
            physics_dt_s=self.model.opt.timestep,
            mechanical_stop_limits={
                name: self.model.jnt_range[self.refs[name]].tolist()
                for name in prepared.assets["relay_packet"]["execution"]["mechanical_stops"][
                    "joint_limits_rad"
                ]
            },
        )
        self.collision_readback = dict(
            geoms=self.model.ngeom, flexes=self.model.nflex, default_plane=self.terrain is None
        )
        self.collision_readback["flex_contact"] = {
            name: getattr(self.model, name).tolist()
            for name in (
                "flex_solref",
                "flex_solimp",
                "flex_friction",
                "flex_margin",
                "flex_contype",
                "flex_conaffinity",
            )
            if hasattr(self.model, name)
        }
        self.collision_readback["surface_profile_scope"] = (
            "ground/wheel geom parameters; authored RM flex contact retained separately"
        )
        self.board = build(folder / "jump_abi4.so")
        self.drive = HostRelayDrive(
            fit,
            self.board,
            folder / "host_firmware",
            1,
            "cpu",
            self.job.control.effort_limits_nm,
            track_hp10=False,
            control_factory=HostControl,
        )
        self.height = torch.tensor([0.34])
        self.leg_center = self.decoder.center.centers(self.height)
        self.motion_center = relay.jump_reference(self.leg_center, torch.zeros_like(self.height))
        self.motion_scale = torch.tensor(
            [self.decoder.leg_scale, self.decoder.leg_scale, self.decoder.wheel_scale] * 2
        )
        self.action_scale, self.action_cap = relay.jump_action_bounds(self.height)
        self.command = torch.tensor([[0.0, 0.0, 0.34]])
        self.reference_q = torch.zeros(1, 6)
        self.control_fault = torch.zeros(1, dtype=torch.bool)
        self.sensor = None
        self.scene = self
        self.normal = np.zeros(2)
        self.actual_ticks = 0
        self.sample = None
        self.kinematic_readback = (
            self.terrain is not None
            and self.terrain.collision_mode == "static-cache"
            and not self.diagnostic
            and not (self.model.nsensor or self.model.nplugin or self.model.ntendon)
            and not (self.model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP)
            and mujoco.get_mjcb_control() is None
        )
        if self.kinematic_readback:
            self._wheel_slot_by_geom = np.full(self.model.ngeom, -1, dtype=np.intp)
            for slot, body in enumerate(self.wheels):
                self._wheel_slot_by_geom[self.model.geom_bodyid == body] = slot
            self._contact_force = np.empty(6)
        if self.diagnostic:
            if self.terrain is not None or not len(self.guide_geoms):
                raise ValueError("Relay diagnostics require the authored guide wheels on a plane")
            self.guide_bodies = np.unique(self.model.geom_bodyid[self.guide_geoms])
            self.restricted_bodies = np.setdiff1d(
                self.body_ids, np.r_[self.wheels, self.guide_bodies]
            )
            self.ground_force = np.zeros((self.model.nbody, 3))
            self.spring_anchors = [
                [
                    (self.model.body(a["body"].rsplit("/", 1)[-1]).id, np.asarray(a["local_m"]))
                    for a in spring["anchors"]
                ]
                for spring in springs
            ]
            if len(self.loop_sites) != 4:
                raise ValueError("Relay diagnostics require four closure site pairs")
            self.collision_readback["flat_diagnostics"] = self.flat_readback()

    def flat_readback(self):
        from native_stand.students.mujoco_solver import readback

        m = self.model
        return dict(
            solver=readback(m, self.solver_refs),
            guide_margin_m=m.geom_margin[self.guide_geoms].tolist(),
            guide_solref=m.geom_solref[self.guide_geoms].tolist(),
            guide_solimp=m.geom_solimp[self.guide_geoms].tolist(),
            knee_solref={k: m.jnt_solref[j].tolist() for k, j in self.knees.items()},
            knee_solimp={k: m.jnt_solimp[j].tolist() for k, j in self.knees.items()},
            total_mass_kg=float(m.body_mass.sum()),
            self_collision_pairs=int(m.npair),
            quaternion_order="xyzw",
            timings=dict(
                actor_age_ms=self.drive.packet_age.tolist(),
                target_delay_ms=self.drive.target_delay.tolist(),
                wheel_delay_ms=self.drive.wheel_delay.tolist(),
            ),
            normal_sampling="solved contact over preceding 1ms; poses are post-integration",
        )

    def _begin(self, *, nominal=True, spawn=None):
        m, d = self.model, self.data
        self.mj.mj_resetData(m, d)
        if self.terrain:
            d.qpos[:2] = self.terrain.spawns[spawn or self.terrain.default_spawn]
        d.qpos[2] = self.pose.root_support_height_m
        if self.terrain:
            d.qpos[2] += float(self.terrain.height(d.qpos[None, :2])[0])
        for name, joint in self.refs.items():
            d.qpos[m.jnt_qposadr[joint]] = self.pose.q[name]
        self.mj.mj_forward(m, d)
        self.drive.tick = self.drive.leg.tick = 0
        self.drive.fresh_episode(*self._binding_packet(), torch.ones(1, 1))
        self.control_fault.zero_()
        self.normal.fill(0)
        if self.diagnostic:
            self.ground_force.fill(0)
        self.sample = self.measured()
        self.sensor = None

    def _binding_packet(self):
        return torch.from_numpy(
            self.data.qpos[self.qids].astype(np.float32)[None]
        ), torch.from_numpy(self.data.qvel[self.vids].astype(np.float32)[None])

    def _motion_obs(self):
        v = self.drive
        if self.sensor is not None and self.sensor[0] == v.tick:
            return self.sensor[1:]
        q, dq = self._binding_packet()
        true = encode_frame(
            self.sample["omega"],
            self.sample["gravity"],
            q,
            dq,
            v.adopted[:, [0, 1, 3, 4]],
            v.adopted[:, [2, 5]],
            self.reference_q,
        )[:, :16]
        sensed = v.report(true, q, dq)[:, :22]
        obs = torch.cat((sensed, encode_task(self.command)), -1)
        self.sensor = (v.tick, obs, true)
        return obs, true

    def _motion_target(self, *, return_mean=False):
        obs, _ = self._motion_obs()
        with torch.inference_mode():
            raw = self.motion.mean(obs)
        if self.terrain is not None and not torch.equal(self.command[:, 2], self.height):
            target = self.decoder.decode(raw, self.command[:, 2])["requested_target"]
        else:
            target = self.motion_center + self.motion_scale * raw.clamp(-1.0, 1.0)
        return (target, raw) if return_mean else target

    def apply_effort(self, motor, NET):
        m, d, mj = self.model, self.data, self.mj
        d.ctrl[self.aids] = motor[0].numpy()
        d.qfrc_applied[:] = 0
        d.qfrc_applied[self.vids] = NET[0].numpy()
        mj.mj_step(m, d)
        self.actual_ticks += 1
        # Read solved forces before refreshing the pose.
        self.normal.fill(0)
        if self.kinematic_readback:
            self._read_rm_wheel_contacts()
        else:
            self._read_contacts()
        if self.kinematic_readback and not (m.opt.enableflags & mj.mjtEnableBit.mjENBL_SLEEP):
            # Keep the actual mj_step/solver and its warmstart. Refresh only the
            # integrated pose and velocity for observation; normal forces above
            # are from the solved interval. The next mj_step does a full forward.
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
        else:
            mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("MuJoCo relay nonfinite physical state")
        sites = d.site_xpos[self.loop_sites]
        if (np.linalg.norm(sites[:, 0] - sites[:, 1], axis=1) > 0.005).any():
            raise ValueError("MuJoCo relay closure residual >5mm; no state projection")
        if self.terrain:
            self.terrain.check_bounds(d.qpos[None, :2])

    def _read_rm_wheel_contacts(self):
        m, d, mj = self.model, self.data, self.mj
        if not d.ncon:
            return
        contacts = d.contact
        ground_geom = self.terrain.contact_geom
        rows = zip(contacts.geom, contacts.flex, contacts.efc_address, strict=True)
        # Read the columns as views without constructing a Python MjContact per row.
        for index, ((a, b), (fa, fb), address) in enumerate(rows):
            if address < 0:
                continue
            geom = ground_geom(a, b, fa, fb)
            if geom >= 0 and (slot := self._wheel_slot_by_geom[geom]) >= 0:
                mj.mj_contactForce(m, d, index, self._contact_force)
                self.normal[slot] += max(0.0, float(self._contact_force[0]))

    def _read_contacts(self):
        m, d, mj = self.model, self.data, self.mj
        if self.diagnostic:
            self.ground_force.fill(0)
        for index, c in enumerate(d.contact):
            if self.terrain:
                robot = self.terrain.robot_geom(c)
            else:
                a, b = c.geom
                robot = b if a in self.ground_ids else a if b in self.ground_ids else None
            if robot is None or robot < 0:
                continue
            body = m.geom_bodyid[robot]
            if body in self.wheels or self.diagnostic:
                if c.efc_address < 0:
                    continue
                force = np.zeros(6)
                mj.mj_contactForce(m, d, index, force)
                if body in self.wheels:
                    self.normal[self.wheels.index(body)] += max(0.0, float(force[0]))
                if self.diagnostic:
                    direction = 1 if c.geom1 in self.ground_ids else -1
                    self.ground_force[body] += direction * (c.frame.reshape(3, 3).T @ force[:3])

    def measured(self):
        m, d, mj = self.model, self.data, self.mj
        rot = d.xmat[self.root].reshape(3, 3)
        velocity = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.root, velocity, 0)
        gravity = rot.T @ np.array([0.0, 0.0, -1.0])
        omega = rot.T @ velocity[:3]
        mj.mj_subtreeVel(m, d)
        surfaces = (
            [0.0, 0.0, 0.0]
            if self.terrain is None
            else self.terrain.height(np.vstack((d.xpos[self.wheels, :2], d.qpos[:2])))
        )
        lengths = []
        clearance, swings = [], []
        for body, hip, geoms, ground in zip(
            self.wheels, self.hips, self.wheel_geoms, surfaces[:2], strict=True
        ):
            delta = rot.T @ (d.xpos[body] - (d.xpos[self.root] + rot @ hip))
            lengths.append(np.linalg.norm(delta[1:]))
            if self.diagnostic:
                swings.append(np.arctan2(-delta[2], -delta[1]))
            bottoms = self._cylinder_bottom(geoms)
            clearance.append(min(bottoms) - ground)

        def row(x):
            return torch.tensor(np.asarray(x)[None], dtype=torch.float32)

        result = _pack_measurement(
            d.qpos,
            velocity,
            d.subtree_linvel[self.root],
            gravity,
            omega,
            lengths,
            self.normal,
            clearance,
            surfaces[2],
        )
        if self.diagnostic:
            spring = []
            for anchors in self.spring_anchors:
                a, b = (d.xpos[i] + d.xmat[i].reshape(3, 3) @ p for i, p in anchors)
                spring.append(np.linalg.norm(a - b))
            sites = d.site_xpos[self.loop_sites]
            result.update(
                COM=row(d.subtree_com[self.root]),
                swing=row(swings),
                closure=row(np.linalg.norm(sites[:, 0] - sites[:, 1], axis=-1)),
                guide_clearance=row([self._cylinder_bottom(self.guide_geoms).min()]),
                guide_contact=row([(self.ground_force[self.guide_bodies, 2] > 1).any()]),
                restricted=row(
                    [(np.linalg.norm(self.ground_force[self.restricted_bodies], axis=-1) > 1).any()]
                ),
                support_force_N=row([self.ground_force[:, 2].clip(0).sum()]),
                spring=row(spring),
                knee_rad=row([d.qpos[m.jnt_qposadr[j]] for j in self.knees.values()]),
            )
        return result

    def _cylinder_bottom(self, geoms):
        d, m = self.data, self.model
        axis = np.abs(d.geom_xmat[geoms, 8])
        radius, half = m.geom_size[geoms, :2].T
        return d.geom_xpos[geoms, 2] - (half * axis + radius * np.sqrt(np.maximum(0, 1 - axis**2)))

    def close(self):
        pass


class MujocoPlayer(RelayPlayer):
    follow_camera = True

    def __init__(self, prepared, jump, motion, folder, *, manual_models=None):
        world = MujocoWorld(prepared, motion, folder)
        self.model, self.data = world.model, world.data
        firmware = None
        if binding := prepared.assets.get("relay_stair_c"):
            from .stair_live_firmware import Firmware

            firmware = Firmware(binding, world.decoder)
        self._initialize(prepared, jump, world, manual_models=manual_models, stair_c=firmware)

    def bind_controls(self, controls):
        pass  # Existing MuJoCo viewer callback / NativeControls own input.

    def pose_sample(self):
        return self.data.xpos[self.env.body_ids].copy(), self.data.xquat[self.env.body_ids][
            :, [1, 2, 3, 0]
        ].copy()

    def pose_packet(self):
        return tuple(torch.as_tensor(value, dtype=torch.float32) for value in self.pose_sample())


class NativeControls(Controls):
    """Read J release on X11; MuJoCo callbacks alone expose only key presses.

    A key callback arms the viewer's focused window. Other windows never own J.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.x = C.CDLL(ctypes.util.find_library("X11"))
        self.x.XOpenDisplay.argtypes = [C.c_char_p]
        self.x.XOpenDisplay.restype = C.c_void_p
        self.display = self.x.XOpenDisplay(os.environ.get("DISPLAY", "").encode())
        if not self.display:
            raise ValueError(
                "Native relay keyboard needs a usable X11 DISPLAY; use web controls otherwise"
            )

        self.x.XStringToKeysym.argtypes = [C.c_char_p]
        self.x.XStringToKeysym.restype = C.c_ulong
        self.x.XKeysymToKeycode.argtypes = [C.c_void_p, C.c_ulong]
        self.x.XKeysymToKeycode.restype = C.c_uint
        self.x.XQueryKeymap.argtypes = [C.c_void_p, C.c_void_p]
        self.x.XGetInputFocus.argtypes = [C.c_void_p, C.POINTER(C.c_ulong), C.POINTER(C.c_int)]
        self.x.XCloseDisplay.argtypes = [C.c_void_p]
        self.code = self.x.XKeysymToKeycode(self.display, self.x.XStringToKeysym(b"j"))
        self.keys = C.create_string_buffer(32)
        self.pending = False
        self.window = 0
        self.require_release = False
        self.jump_key = False

    def key(self, keycode):
        if keycode in (ord("j"), ord("J")):
            if not self.require_release:
                self.pending = True
        else:
            super().key(keycode)

    def sync(self, plant):
        focus = C.c_ulong()
        revert = C.c_int()
        self.x.XGetInputFocus(self.display, C.byref(focus), C.byref(revert))
        if self.pending:
            self.window = focus.value
        self.x.XQueryKeymap(self.display, self.keys)
        held = bool(self.keys.raw[self.code // 8] & (1 << (self.code % 8)))
        if self.window and focus.value != self.window:
            self.window = 0
            self.require_release = held
        if not held:
            self.require_release = False
        self.jump_key = bool(self.window and focus.value == self.window and (held or self.pending))
        self.pending = False

    def close(self):
        if self.display:
            self.x.XCloseDisplay(self.display)
            self.display = None
