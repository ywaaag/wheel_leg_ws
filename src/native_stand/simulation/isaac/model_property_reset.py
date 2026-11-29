"""V4 reset DR on the PhysX host property interface."""

from __future__ import annotations

from .observability import count, section

ASSET_KEY = "motion_model_property_reset"
VERSION = "motion_physx_property_reset_v1"


class ModelPropertyReset:
    """Reuse native setter buffers; move only the selected GPU rows to the host."""

    def __init__(self, dr, tensor, native, *, compliant=False):
        import torch

        self.view = dr.env.robot.root_view
        self.tensor, self.native = tensor, native
        if dr.n > 2**24:
            raise ValueError("Motion model reset indices must fit exactly in a float32 row")
        self.buffers = {}
        self.arguments = {}
        self.columns = torch.tensor(dr.columns, dtype=torch.long, device="cpu")
        for name in ("masses", "coms", "inertias", "material_properties"):
            actual = getattr(self.view, "get_" + name)()
            host = tensor(actual)
            if host.device.type != "cpu" or host.dtype != torch.float32 or len(host) != dr.n:
                raise RuntimeError("Motion reset needs PhysX CPU model property buffers: " + name)
            self.buffers[name] = buffer = host.contiguous().clone()
            self.arguments[name] = native(actual, buffer)[0]
        data = dr.env.robot.data
        # Preserve the IsaacLab setter's cache updates in the same buffers. In
        # particular, at the same physics tick CoM may already have been read.
        self.cache = (data.body_mass.torch, data.body_com_pose_b.torch, data.body_inertia.torch)
        self.bodies = self.buffers["masses"].shape[1]
        self.dynamics_width = self.bodies * 10 + 7
        self.previous = torch.full(
            (dr.n, self.dynamics_width), float("nan"), device="cpu", dtype=torch.float32
        )
        self.host = torch.empty(
            dr.n,
            1 + self.dynamics_width + 4 + (4 if compliant else 0),
            device="cpu",
            dtype=torch.float32,
        )
        self.material_rewrite_wheels = 0

    def _rewrite_wheel_material(self, dr, selected, expected, bad, measurement):
        # The bulk articulation API may return the default material for a
        # single wheel in a mixed reset. Retry exactly that shape through its
        # named native view, then require cross-view readback again.
        contact = getattr(dr, "contact", None)
        if contact is None or len(contact.wheels) != 2:
            return
        for side, view in enumerate(contact.wheels):
            pending = bad[:, side]
            rows = selected[pending]
            if not len(rows):
                continue
            reference = view.get_material_properties()
            material = self.tensor(reference).clone()
            if material.shape != (dr.n, 1, 3):
                raise RuntimeError("Motion wheel material rewrite needs a one-shape body view")
            material[rows, 0] = expected[pending, side]
            view.set_material_properties(*self.native(reference, material, rows.int()))
            self.material_rewrite_wheels += len(rows)
            count(measurement, "motion.material_readback_rewrite_wheels", len(rows))

    def _set(self, name, index, measurement):
        count(measurement, "motion.model_property_setters", reason=name)
        count(
            measurement, "motion.model_property_set_pool_rows", len(self.buffers[name]), reason=name
        )
        count(measurement, "motion.model_property_set_rows", len(index), reason=name)
        argument = self.arguments[name]
        getattr(self.view, "set_" + name)(argument, self.native(argument, index)[0])

    def _get(self, name, ids, measurement):
        value = self.tensor(getattr(self.view, "get_" + name)())
        count(measurement, "motion.model_property_getters", reason=name)
        count(measurement, "motion.model_property_get_pool_rows", len(value), reason=name)
        count(measurement, "motion.model_property_get_rows", len(ids), reason=name)
        return value[ids]

    def reset(self, dr, ids, expected_contact=None, *, measurement):
        import torch

        # Same draw and operation order as the frozen DR; the V4 per-body
        # ratios are in addition to the shared per-environment root factor.
        n = self.bodies
        mass = dr.mass0[ids] * dr.root_mass[ids]
        inertia = dr.inertia0[ids] * dr.root_mass[ids, :, None]
        com = dr.com0[ids, 0].clone()
        com[:, :3] += dr.com[ids]
        for side, bodies in enumerate(dr.body_ids):
            ratio = dr.t.leg.x.reshape(dr.n, 2, -1)[ids, side, 0]
            mass[:, bodies] *= ratio[:, None]
            inertia[:, bodies] *= ratio[:, None, None]

        parent = "motion.execution_reset"
        with section(measurement, "motion.model_property_transfer", parent=parent):
            # Small integer IDs are exactly representable in the float32 transfer.
            packed = torch.cat(
                (
                    ids.to(torch.float32)[:, None],
                    mass,
                    com,
                    inertia.flatten(1),
                    2 * dr.mu[ids] - 0.5,
                    2 * dr.restitution[ids],
                    *((expected_contact,) if expected_contact is not None else ()),
                ),
                dim=1,
            )
            host = self.host[: len(ids)]
            host.copy_(packed)
            count(measurement, "motion.model_property_transfer_rows", len(ids))
            if packed.is_cuda:
                count(
                    measurement,
                    "motion.explicit_transfer_bytes",
                    packed.numel() * packed.element_size(),
                    reason="reset_property_rows_to_host",
                )

        index = host[:, 0].to(torch.int32)
        selected = index.long()
        desired = host[:, 1 : 1 + self.dynamics_width]
        # A verified identical triple needs no model write. CoM and inertia
        # stay grouped because PhysX may change the principal axes in either setter.
        changed = (self.previous[selected] != desired).any(-1)
        write = selected[changed]
        mass_host, com_host, inertia_host = desired.split((n, 7, n * 9), dim=1)
        inertia_host = inertia_host.reshape(len(ids), n, 9)
        wheel = host[:, 1 + self.dynamics_width :]
        friction, bounce = wheel[:, :2], wheel[:, 2:4]
        material = self.buffers["material_properties"]
        col = self.columns

        with section(measurement, "motion.model_property_write", parent=parent):
            # These are zero-copy views of the public IsaacLab data buffers.
            self.cache[0][ids] = mass
            self.cache[1][ids, 0] = com
            self.cache[2][ids] = inertia
            count(measurement, "motion.model_property_unchanged_rows", len(ids) - len(write))
            if len(write):
                self.buffers["masses"][write] = mass_host[changed]
                self.buffers["coms"][write, 0] = com_host[changed]
                self.buffers["inertias"][write] = inertia_host[changed]
                write_index = index[changed]
                for name in ("masses", "coms", "inertias"):
                    self._set(name, write_index, measurement)
            material[selected] = self._get("material_properties", selected, measurement)
            material[selected[:, None], col, :2] = friction[..., None]
            material[selected[:, None], col, 2] = bounce
            self._set("material_properties", index, measurement)

        with section(measurement, "motion.model_property_readback", parent=parent):
            actual_mass = self._get("masses", selected, measurement)
            actual_inertia = self._get("inertias", selected, measurement)
            actual_com = self._get("coms", selected, measurement)
            actual_material = self._get("material_properties", selected, measurement)[:, col]
            if not torch.allclose(actual_mass, mass_host, atol=2e-6, rtol=1e-5) or (
                not torch.allclose(actual_inertia, inertia_host, atol=2e-7, rtol=1e-5)
            ):
                raise RuntimeError("sampled body mass/inertia readback differs")
            if not torch.allclose(actual_com[:, 0, :3], com_host[:, :3], atol=1e-6, rtol=0):
                raise RuntimeError("sampled CoM readback differs")
            if not torch.allclose(
                actual_material[..., :2], friction[..., None], atol=1e-6, rtol=0
            ) or (not torch.allclose(actual_material[..., 2], bounce, atol=1e-6, rtol=0)):
                expected = torch.cat((friction[..., None].expand(-1, -1, 2), bounce[..., None]), -1)
                bad = (~torch.isclose(actual_material, expected, atol=1e-6, rtol=0)).any(-1)
                self._rewrite_wheel_material(dr, selected, expected, bad, measurement)
                actual_material = self._get("material_properties", selected, measurement)[:, col]
                bad = (~torch.isclose(actual_material, expected, atol=1e-6, rtol=0)).any(dim=(1, 2))
                if bool(bad.any()):
                    rows = bad.nonzero().flatten()[:8]
                    raise RuntimeError(
                        "wheel material readback differs after named-wheel retry: "
                        f"rows={selected[rows].tolist()}, expected={expected[rows].tolist()}, "
                        f"actual={actual_material[rows].tolist()}"
                    )
            # Retain non-root mass frames as actually chosen by the solver.
            self.buffers["coms"][selected] = actual_com
            self.previous[selected] = desired
            count(measurement, "motion.model_property_verified_rows", len(ids))

        dr.last_readback = dict(
            rows=len(ids),
            all_named_body_mass_inertia_verified=True,
            CoM_verified=True,
            material_static_dynamic_restitution_verified=True,
            friction_combine="average",
            restitution_combine="average",
            motor_hard_caps_unchanged=True,
            model_property_reset=VERSION,
            model_property_written_rows=len(write),
            model_property_material_rewrite_wheels=self.material_rewrite_wheels,
        )
        if expected_contact is not None:
            return selected, wheel[:, 4:]


def dr_factory(base_class):
    """Replace just the native dynamics/material exchange for ordinary V4 resets."""
    from .contact_materials import native_arguments, physics_tensor

    class BufferedDR(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_property_reset = ModelPropertyReset(self, physics_tensor, native_arguments)
            self._property_measurement = getattr(self.env, "measurement", None)

        def _physics(self, ids):
            self.model_property_reset.reset(self, ids, measurement=self._property_measurement)

    return BufferedDR
