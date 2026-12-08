"""Native PhysX material API adapter. No emulated external contact forces."""

from __future__ import annotations

import torch

from native_stand.tasks.motion.complete_matrix import VERIFIED_WHEEL_MATERIAL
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


def rigid_material_grid(request, strength):
    """Fallback order on the existing V4 discrete friction/restitution grid."""
    mu = torch.arange(10, 18, dtype=request.dtype) / 20
    bounce = torch.arange(3, dtype=request.dtype) / 10
    grid = torch.cartesian_prod(mu, bounce)
    grid = torch.stack((2 * grid[:, 0] - 0.5, 2 * grid[:, 0] - 0.5, 2 * grid[:, 1]), -1)
    # Exclude the upper half-bin's single endpoint; it has zero sampling mass.
    max_mu = torch.floor(10.5 + 15 * strength - 1e-5) / 20
    max_bounce = torch.floor(0.5 + 5 * strength - 1e-5) / 10
    allowed = (grid[:, 0] <= 2 * max_mu[:, None] - 0.5) & (grid[:, 2] <= 2 * max_bounce[:, None])
    delta = (grid - request[:, None]).abs()
    allowed &= delta.amax(-1) > 1e-6
    # Keep traction where possible; change bounce before moving to another mu bin.
    rank = (delta[..., 0] * 10 + delta[..., 2]).masked_fill(~allowed, torch.inf)
    order = rank.argsort(dim=-1, stable=True)
    return grid[order], allowed.gather(1, order)


def write_verified_rigid(view, buffer, rows, strength, *, measurement, force=False):
    """Reject a misassigned PhysX material; only step with a checked legal assignment."""
    original = buffer[rows, 0].clone()
    chosen = original.clone()

    def read_material():
        return read_native(
            view, "get_material_properties", measurement=measurement, used_rows=len(rows)
        )

    def write(ref, pending):
        write_native(
            view,
            "set_material_properties",
            (buffer, rows[pending].int()),
            measurement=measurement,
            material_source=ref,
        )
        ref = read_material()
        incorrect = ~torch.isclose(physics_tensor(ref)[rows, 0], chosen, atol=1e-6, rtol=0).all(-1)
        return ref, incorrect

    ref = read_material()
    wrong = ~torch.isclose(physics_tensor(ref)[rows, 0], chosen, atol=1e-6, rtol=0).all(-1)
    if force or bool(wrong.any()):
        ref, wrong = write(ref, torch.ones_like(wrong) if force else wrong)
    if bool(wrong.any()):
        alternatives, allowed = rigid_material_grid(original, strength)
        for options, eligible in zip(alternatives.unbind(1), allowed.unbind(1), strict=True):
            attempt = wrong & eligible
            if not bool(attempt.any()):
                break
            chosen[attempt] = buffer[rows[attempt], 0] = options[attempt]
            ref, wrong = write(ref, attempt)
            if not bool(wrong.any()):
                break
    if bool(wrong.any()):
        raise RuntimeError(
            f"No verified rigid material in the V4 grid for wheel rows {rows[wrong].tolist()}"
        )
    changed = int((chosen != original).any(-1).sum())
    count(measurement, "motion.ordinary_material_reselected_wheels", changed)
    return physics_tensor(ref)[rows, 0], changed


def _ordinary_mismatch(actual, expected, soft):
    wrong = ~torch.isclose(actual, expected, atol=1e-6, rtol=0)
    return wrong[..., :2].any(-1) | (wrong[..., 2] & ~soft[:, None])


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
        self.verified_grid = (
            getattr(dr.env, "motion_matrix_wheel_material_write", None) == VERIFIED_WHEEL_MATERIAL
        )
        self.material_reselections = self.rigid_wheel_assignments = 0
        self.cross_view_repairs = 0
        self._possibly_soft = torch.ones(dr.n, dtype=torch.bool)
        self._wheel_frontends = [None, None]

    def reset_verified(self, ids, host, desired, friction, bounce, strength):
        with section(self.measurement, "motion.contact_reset"):
            count(self.measurement, "motion.contact_reset_rows", len(ids))
            self._reset(ids, host, desired, ordinary_plan=(friction, bounce, strength))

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

    def _read_ordinary(self, view, rows):
        return read_native(
            view, "get_material_properties", measurement=self.measurement, used_rows=len(rows)
        )

    def _write_compliance(self, side, rows, reference=None):
        view = self.wheels[side]
        if reference is None:
            # Only the wrapper type is needed for the setter. Keep one reference
            # per view; these old values are never used as evidence of a write.
            reference = self._wheel_frontends[side]
            if reference is None:
                reference = self._wheel_frontends[side] = self._read_ordinary(view, ())
        write_native(
            view,
            "set_compliant_material_properties",
            (self._compliant, self._modes, rows),
            measurement=self.measurement,
            material_source=reference,
        )

    def _read_final_ordinary(self, host):
        return cpu(
            self.tensor(self._read_ordinary(self.view, host)),
            self.measurement,
            reason="articulation_material_to_host",
        )[host[:, None], self._columns[None]]

    def _repair_final_ordinary(self, host, checked, desired, soft, strength, wrong):
        initial = checked.clone()
        measurement = self.measurement
        for attempt in range(3):
            for side, view in enumerate(self.wheels):
                pending = wrong[:, side]
                selected = host[pending]
                if not len(selected):
                    continue
                # A corrupted rigid wheel can now carry soft K/C. As on a
                # normal soft-to-rigid reset, clear C before restoring bounce.
                self._compliant[selected, 0, :2] = checked[pending, side, :2]
                self._compliant[selected, 0, 2] = desired[pending, side]
                self._compliant[selected, 0, 3] = desired[pending, side + 2]
                self._write_compliance(side, selected.int())
                rigid = pending & ~soft
                rows = host[rigid]
                if not len(rows):
                    continue
                local_strength = strength[rigid]
                requested = checked[rigid, side]
                if attempt:
                    # A verified local assignment can still conflict after the
                    # other wheel writes. Keep alternate draws on the V4 grid.
                    options, eligible = rigid_material_grid(initial[rigid, side], local_strength)
                    rank = attempt - 1
                    requested = torch.where(eligible[:, rank, None], options[:, rank], requested)
                self._ordinary[rows, 0] = requested
                accepted, _ = write_verified_rigid(
                    view, self._ordinary, rows, local_strength, measurement=measurement, force=True
                )
                changed = int((accepted != checked[rigid, side]).any(-1).sum())
                self.material_reselections += changed
                count(measurement, "motion.ordinary_material_cross_view_reselected_wheels", changed)
                checked[rigid, side] = accepted
            actual = self._read_final_ordinary(host)
            wrong = _ordinary_mismatch(actual, checked, soft)
            if not bool(wrong.any()):
                self.cross_view_repairs += 1
                count(measurement, "motion.ordinary_material_cross_view_repairs")
                return actual
        bad = wrong.any(-1).nonzero().flatten()[:8]
        rows = host[bad]
        named = torch.stack(
            [self.tensor(self._read_ordinary(view, rows))[rows, 0] for view in self.wheels], 1
        )
        raise RuntimeError(
            "Final wheel material does not match its verified native assignment after 3 repairs: "
            f"rows={rows.tolist()}, bad_wheels={wrong[bad].tolist()}, soft={soft[bad].tolist()}, "
            f"strength={strength[bad].tolist()}, initially_verified={initial[bad].tolist()}, "
            f"expected={checked[bad].tolist()}, articulation={actual[bad].tolist()}, "
            f"wheel_views={named.tolist()}"
        )

    def _reset(self, ids, host, desired, *, ordinary_plan=None):
        dr, measurement = self.dr, self.measurement
        soft_mask = (desired[:, :2] > 0).any(-1)
        soft, rigid = host[soft_mask], host[~soft_mask]
        index = host.to(torch.int32)
        rigid_index = rigid.to(torch.int32)
        data = self._compliant
        checked = None
        if ordinary_plan is not None:
            friction, bounce, strength = ordinary_plan
            checked = torch.stack((friction, friction, bounce), -1)
            # No redundant K/C write on a known rigid wheel. If a row was soft
            # (or is fresh), clear the old K/C and verify the final material.
            writes = host[soft_mask | self._possibly_soft[host]]
        for side, view in enumerate(self.wheels):
            material_source = None
            if checked is None:
                material_source = self._read_ordinary(view, host)
                material = cpu(
                    self.tensor(material_source), measurement, reason="wheel_material_to_host"
                )
            # The native setter consumes only indexed rows, and each named
            # wheel view has one shape. Both K/C columns are replaced there.
            data[host, :, :2] = (
                material[host, :, :2] if checked is None else checked[:, side, None, :2]
            )
            data[host, 0, 2] = desired[:, side]
            data[host, 0, 3] = desired[:, side + 2]
            if len(rigid) and checked is None:
                self._ordinary[rigid] = material[rigid]
            # Native RigidBodyView uses [body_count,3] modes (articulation
            # setter uses an extra shape axis). Only wheel links are touched.
            compliance_rows = index if checked is None else writes.int()
            if len(compliance_rows):
                self._write_compliance(side, compliance_rows, material_source)
            if len(rigid):
                # Clear residual damping first, then restore ordinary bounce.
                if checked is None:
                    write_native(
                        view,
                        "set_material_properties",
                        (self._ordinary, rigid_index),
                        measurement=measurement,
                        material_source=material_source,
                    )
                else:
                    self._ordinary[rigid, 0] = checked[~soft_mask, side]
                    accepted, changed = write_verified_rigid(
                        view, self._ordinary, rigid, strength[~soft_mask], measurement=measurement
                    )
                    checked[~soft_mask, side] = accepted
                    self.material_reselections += changed
                    self.rigid_wheel_assignments += len(rigid)
            if checked is not None:
                # A side read made before writing the other wheel cannot prove
                # the final friction. The rigid writer and final articulation
                # read below already cover both scopes.
                continue
            after = cpu(
                self.tensor(self._read_ordinary(view, host)),
                measurement,
                reason="wheel_material_readback_to_host",
            )
            if not torch.allclose(after[host, :, :2], data[host, :, :2], atol=1e-6, rtol=0):
                raise RuntimeError("Compliance update changed wheel friction")
        # Cross-view readback from the original articulation proves the named
        # wheel setters reached the same shapes used by the existing DR.
        ordinary_material = self._read_final_ordinary(host)
        if checked is not None:
            wrong = _ordinary_mismatch(ordinary_material, checked, soft_mask)
            if bool(wrong.any()):
                ordinary_material = self._repair_final_ordinary(
                    host, checked, desired, soft_mask, strength, wrong
                )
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
        ordinary = ordinary_material[..., 2]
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
        if checked is not None:
            self._possibly_soft[host] = soft_mask
            adopted = torch.stack(
                ((ordinary_material[..., 0] + 0.5) * 0.5, ordinary.clamp_min(0) * 0.5), dim=1
            ).to(dr.device)
            dr.mu[ids] = adopted[:, 0]
            dr.restitution[ids] = adopted[:, 1]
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
        if checked is None:
            dr.last_readback["ordinary_restitution_verified_before_contact_override"] = True
        else:
            dr.last_readback["material_static_dynamic_restitution_verified"] = True
            self.last_readback.update(
                material_write_version=VERIFIED_WHEEL_MATERIAL,
                material_reselections=self.material_reselections,
                rigid_wheel_assignments=self.rigid_wheel_assignments,
                cross_view_repairs=self.cross_view_repairs,
            )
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
                    self,
                    physics_tensor,
                    native_arguments,
                    compliant=True,
                    contact_writer=self.contact.reset_verified
                    if self.contact.verified_grid
                    else None,
                )

        def _physics(self, ids):
            if self.model_property_reset is None:
                super()._physics(ids)
                self.contact.reset(ids)
                return
            plan = self.model_property_reset.reset(
                self, ids, self.contact.request(ids), measurement=self.contact.measurement
            )
            if not self.contact.verified_grid:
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
