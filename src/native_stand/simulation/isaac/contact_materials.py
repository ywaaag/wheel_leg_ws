"""Native PhysX material API adapter. No emulated external contact forces."""

from __future__ import annotations

import torch

from native_stand.tasks.motion.contact_randomization import sample, validate

from .observability import count, cpu, section


def physics_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    import warp as wp

    if isinstance(value, wp.array):
        return wp.to_torch(value)
    raise TypeError("Unsupported native material tensor: " + type(value).__name__)


def read_native(view, name, *, measurement=None, used_rows=0, reason=None):
    with section(measurement, "motion.material_getters"):
        result = getattr(view, name)()
    count(measurement, "motion.material_getter_calls", reason=reason or name)
    values = result if isinstance(result, tuple) else (result,)
    count(measurement, "motion.material_getter_pool_rows", values[0].shape[0], reason=name)
    count(measurement, "motion.material_getter_used_rows", used_rows, reason=name)
    return result


def write_native(view, name, tensors, *, measurement=None, material_source=None):
    # The same view's already-required material read identifies its native frontend.
    # Avoid rereading a full pool merely to inspect the Python wrapper type.
    if material_source is None:
        material_source = read_native(
            view, "get_material_properties", measurement=measurement, reason="frontend_probe"
        )
    count(measurement, "motion.material_setter_calls", reason=name)
    count(measurement, "motion.material_setter_buffer_rows", tensors[0].shape[0], reason=name)
    count(measurement, "motion.material_setter_used_rows", tensors[-1].numel(), reason=name)
    count(
        measurement,
        "motion.material_setter_buffer_bytes",
        sum(x.numel() * x.element_size() for x in tensors),
        reason=name,
    )
    converted = native_arguments(material_source, *tensors)
    with section(measurement, "motion.material_setters"):
        getattr(view, name)(*converted)


def native_arguments(reference, *tensors):
    if isinstance(reference, torch.Tensor):
        return tensors
    import warp as wp

    if not isinstance(reference, wp.array):
        raise TypeError("Unsupported native PhysX frontend")
    return tuple(
        wp.from_torch(
            x.contiguous(),
            dtype={torch.float32: wp.float32, torch.uint8: wp.uint8, torch.int32: wp.int32}[
                x.dtype
            ],
        )
        for x in tensors
    )


def check_scene_materials(env):
    """The tensor setter preserves force/acceleration-spring interpretation."""
    stage = env.sim.stage
    paths = (env.cfg.ground_material_path, "/World/recovery_dr_wheel_material")
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Declared contact material is missing: " + path)
        acceleration = prim.GetAttribute("physxMaterial:compliantContactAccelerationSpring").Get()
        if acceleration:
            raise RuntimeError(
                "Contact K/C contract requires force spring, not acceleration spring"
            )
        if (
            path == paths[0]
            and (prim.GetAttribute("physxMaterial:compliantContactStiffness").Get() or 0) != 0
        ):
            raise RuntimeError("Contact DR requires rigid ground; do not combine two soft surfaces")


class ContactMaterials:
    def __init__(self, dr, config, noise, tensor):
        self.dr, self.config, self.noise, self.tensor = dr, validate(config), noise, tensor
        self.measurement = getattr(dr.env, "measurement", None)
        self.view = dr.env.robot.root_view
        for name in ("get_compliant_material_properties", "set_compliant_material_properties"):
            if not callable(getattr(self.view, name, None)):
                raise RuntimeError("Native PhysX compliant-material API required: " + name)
        self.wheels = []
        for side in ("left", "right"):
            paths = [p for p in self.view.link_paths[0] if p.endswith("/" + side + "_wheel")]
            if len(paths) != 1 or "/env_0/" not in paths[0]:
                raise RuntimeError("Wheel collision view needs the actual named environment0 link")
            pattern = paths[0].replace("/env_0/", "/env_*/")
            view = dr.env.robot._physics_sim_view.create_rigid_body_view(pattern)
            if view.count != dr.n or view.max_shapes != 1:
                raise RuntimeError("Wheel collision view row/shape mapping differs")
            self.wheels.append(view)
        self.actual = torch.zeros(dr.n, 4, device=dr.device)
        self._compliant = torch.zeros(dr.n, 1, 4, device="cpu", dtype=torch.float32)
        self._ordinary = torch.zeros(dr.n, 1, 3, device="cpu", dtype=torch.float32)
        self._modes = torch.zeros(dr.n, 3, dtype=torch.uint8, device="cpu")
        self._columns = torch.tensor(dr.columns, dtype=torch.long, device="cpu")
        self.last_readback = None

    def reset(self, ids, *, host_plan=None):
        count(self.measurement, "motion.contact_reset_rows", len(ids))
        with section(self.measurement, "motion.contact_reset"):
            if host_plan is None:
                host = cpu(ids, self.measurement, reason="contact_reset_indices_to_host").long()
                desired = cpu(
                    self.request(ids), self.measurement, reason="contact_reset_values_to_host"
                )
            else:
                host, desired = host_plan
            self._reset(ids, host, desired)

    def request(self, ids):
        dr, config = self.dr, self.config
        expected = self.actual.new_zeros(len(ids), 4)
        active = (dr.profiles[ids] == 0) & (dr.amplitude[ids, 0] > 0)
        rigid = getattr(dr.env, "motion_downhill_rigid_rows", None)
        if rigid is not None:
            active &= ~rigid[ids]
        selected = ids[active]
        if len(selected):
            u = self.noise(dr.episodes[selected], selected, 5, 19031)
            expected[active] = sample(u, dr.amplitude[selected, 0], config)
        return expected

    def _reset(self, ids, host, desired):
        dr, measurement = self.dr, self.measurement
        soft_mask = (desired[:, :2] > 0).any(-1)
        soft, rigid = host[soft_mask], host[~soft_mask]
        index = host.to(torch.int32)
        rigid_index = rigid.to(torch.int32)
        data = self._compliant
        for side, view in enumerate(self.wheels):
            material_source = read_native(
                view, "get_material_properties", measurement=measurement, used_rows=len(ids)
            )
            material = cpu(
                self.tensor(material_source),
                measurement,
                reason="wheel_material_to_host",
            )
            # The native setter consumes only indexed rows, and each named
            # wheel view has one shape. Both K/C columns are replaced there.
            data[host, :, :2] = material[host, :, :2]
            data[host, 0, 2] = desired[:, side]
            data[host, 0, 3] = desired[:, side + 2]
            if len(rigid):
                self._ordinary[rigid] = material[rigid]
            # Native RigidBodyView uses [body_count,3] modes (articulation
            # setter uses an extra shape axis). Only wheel links are touched.
            write_native(
                view,
                "set_compliant_material_properties",
                (data, self._modes, index),
                measurement=measurement,
                material_source=material_source,
            )
            if len(rigid):
                # Clear residual damping first, then restore ordinary bounce.
                write_native(
                    view,
                    "set_material_properties",
                    (self._ordinary, rigid_index),
                    measurement=measurement,
                    material_source=material_source,
                )
            after = cpu(
                self.tensor(
                    read_native(
                        view, "get_material_properties", measurement=measurement, used_rows=len(ids)
                    )
                ),
                measurement,
                reason="wheel_material_readback_to_host",
            )
            if not torch.allclose(after[host, :, :2], data[host, :, :2], atol=1e-6, rtol=0):
                raise RuntimeError("Compliance update changed wheel friction")
        # Cross-view readback from the original articulation proves the named
        # wheel setters reached the same shapes used by the existing DR.
        actual_sd, actual_modes = read_native(
            self.view,
            "get_compliant_material_properties",
            measurement=measurement,
            used_rows=len(ids),
        )
        actual_sd = cpu(
            self.tensor(actual_sd), measurement, reason="articulation_compliance_to_host"
        )
        actual_modes = cpu(
            self.tensor(actual_modes), measurement, reason="articulation_modes_to_host"
        )
        columns = self._columns
        actual = actual_sd[host[:, None], columns[None]]
        raw_stiffness = actual[..., 0]
        ordinary = cpu(
            self.tensor(
                read_native(
                    self.view,
                    "get_material_properties",
                    measurement=measurement,
                    used_rows=len(ids),
                )
            ),
            measurement,
            reason="articulation_material_to_host",
        )[host[:, None], columns[None], 2]
        # PhysX6 returns +inf stiffness for a rigid material. Preserve that raw
        # identity and encode disabled compliance as0 in the finite Critic.
        # Only positive-infinite K with ordinary restitution and zero C is
        # admissible; a missing/failed soft write still disagrees with desired.
        rigid_native = torch.isposinf(raw_stiffness) & (ordinary >= 0) & (actual[..., 1] == 0)
        stiffness = torch.where(rigid_native, 0.0, raw_stiffness)
        actual = torch.cat((stiffness, actual[..., 1]), -1)
        if not torch.allclose(actual, desired, rtol=2e-5, atol=1e-5):
            import json

            bad = torch.where(~torch.isclose(actual, desired, rtol=2e-5, atol=1e-5).all(-1))[0][:8]
            rows = host[bad]
            detail = dict(
                selected_envs=rows.tolist(),
                articulation_wheel_shape_columns=dr.columns,
                expected=desired[bad].tolist(),
                actual_articulation=actual[bad].tolist(),
                actual_wheel_views=[
                    cpu(
                        self.tensor(
                            read_native(
                                v,
                                "get_compliant_material_properties",
                                measurement=measurement,
                                used_rows=len(rows),
                                reason="failure_readback",
                            )[0]
                        ),
                        measurement,
                        reason="failure_readback_to_host",
                    )[rows].tolist()
                    for v in self.wheels
                ],
                wheel_view_paths=[
                    [v.prim_paths[int(i)] for i in rows] if hasattr(v, "prim_paths") else None
                    for v in self.wheels
                ],
            )
            raise RuntimeError(
                "Actual wheel contact stiffness/damping readback differs: "
                + json.dumps(detail)[:4000]
            )
        if len(soft) and bool((actual_modes[soft[:, None], columns[None]] != 0).any()):
            raise RuntimeError("Actual compliant material combine mode differs")
        if actual.device != self.actual.device:
            count(
                measurement,
                "motion.explicit_transfer_bytes",
                actual.numel() * actual.element_size(),
                reason="contact_context_to_device",
            )
        self.actual[ids] = actual.to(self.actual)
        # Ordinary restitution is not active for the compliant normal force.
        dr.restitution[ids[soft_mask.to(ids.device)]] = 0
        self.last_readback = dict(
            rows=len(ids),
            compliant_rows=len(soft),
            actual_native_material_values_verified=True,
            contact_force_response_validated=False,
            stiffness_n_m=actual[:, :2].tolist(),
            damping_ns_m=actual[:, 2:].tolist(),
            nonwheel_unchanged=True,
            native_rigid_positive_infinite_stiffness_rows=int(rigid_native.any(-1).sum()),
            critic_zero_stiffness_means="rigid/disabled, not a zero-stiffness soft spring",
            write_scope="two named wheel RigidBodyViews; readback via original ArticulationView",
        )
        dr.last_readback["ordinary_restitution_verified_before_contact_override"] = True
        dr.last_readback["wheel_contact"] = self.last_readback


def dr_factory(base_class, config, noise, *, optimize_reset=False):
    validate(config)

    class ContactDR(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            check_scene_materials(self.env)
            self.contact = ContactMaterials(self, config, noise, physics_tensor)
            self.model_property_reset = None
            if optimize_reset:
                from .model_property_reset import ModelPropertyReset

                self.model_property_reset = ModelPropertyReset(
                    self, physics_tensor, native_arguments, compliant=True
                )

        def _physics(self, ids):
            if self.model_property_reset is None:
                super()._physics(ids)
                self.contact.reset(ids)
                return
            plan = self.model_property_reset.reset(
                self, ids, self.contact.request(ids), measurement=self.contact.measurement
            )
            self.contact.reset(ids, host_plan=plan)

        def summary(self):
            result = super().summary()
            actual = self.contact.actual
            result["wheel_contact"] = dict(
                configuration=config,
                actual_stiffness_min_max=[float(actual[:, :2].min()), float(actual[:, :2].max())],
                actual_damping_min_max=[float(actual[:, 2:].min()), float(actual[:, 2:].max())],
                last_readback=self.contact.last_readback,
            )
            return result

    return ContactDR
