"""Reduce isolated downhill tread or custom matrix terrain contacts."""

from __future__ import annotations

import re

import torch
import warp as wp

from .motion_downhill_scene import collider_path


@wp.kernel
def _reduce(
    forces: wp.array2d(dtype=wp.float32),
    points: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    separation: wp.array2d(dtype=wp.float32),
    counts: wp.array2d(dtype=wp.uint32),
    starts: wp.array2d(dtype=wp.uint32),
    row_for_sensor: wp.array(dtype=wp.int32),
    origins: wp.array(dtype=wp.vec3),
    rows_risers: wp.array(dtype=wp.int32),
    rise: float,
    depth: float,
    width: float,
    approach: float,
    runout: float,
    margin: float,
    track_runout: bool,
    track_gaps: bool,
    result: wp.array2d(dtype=wp.float32),
):
    i = wp.tid()
    row = row_for_sensor[i]
    origin = origins[row]
    n_steps = rows_risers[row]
    for k in range(result.shape[1]):
        result[i, k] = 0.0
    raw_index = result.shape[1] - 1
    gap_index = raw_index - 1
    if track_gaps:
        result[i, gap_index] = 1.0

    start = wp.int32(starts[i, 0])
    count = wp.int32(counts[i, 0])
    peak = wp.float32(0.0)
    invalid = count > 0 and (start < 0 or count > forces.shape[0] - start)
    if not invalid:
        for j in range(count):
            k = start + j
            force = forces[k, 0]
            gap = separation[k, 0]
            p = points[k] - origin
            n = normals[k]
            if not (
                wp.isfinite(force)
                and wp.isfinite(gap)
                and wp.isfinite(p[0])
                and wp.isfinite(p[1])
                and wp.isfinite(p[2])
                and wp.isfinite(n[0])
                and wp.isfinite(n[1])
                and wp.isfinite(n[2])
            ):
                invalid = True
            elif force > 0.0:
                # The filtered pair is already this lane, including risers.
                # Non-wheel chassis contact also matters on a vertical face.
                peak += force
                if track_gaps:
                    result[i, gap_index] = wp.min(result[i, gap_index], gap)
                tread = wp.int32(wp.floor(-p[2] / rise + 0.5))
                if (
                    n_steps > 0
                    and tread >= 0
                    and tread <= n_steps
                    and wp.abs(gap) <= margin
                    and wp.abs(p[0]) <= width * 0.5 + margin
                    and n[2] >= 0.70
                    and n[2] > wp.abs(n[1])
                    and wp.abs(p[2] + wp.float32(tread) * rise) <= margin
                ):
                    lo = -approach
                    if tread > 0:
                        lo = wp.float32(tread - 1) * depth
                    hi = wp.float32(tread) * depth
                    if tread == n_steps:
                        hi += runout
                    if p[1] >= lo - margin and p[1] <= hi + margin:
                        result[i, tread] = result[i, tread] + force * n[2]
                        if (
                            track_runout
                            and tread == n_steps
                            and p[1] >= wp.float32(n_steps) * depth
                        ):
                            result[i, raw_index - 1] = result[i, raw_index - 1] + force * n[2]
    result[i, raw_index] = -1.0 if invalid else peak


class ContactPairs:
    """One contact view and one reduction for all downhill rows and links."""

    def __init__(self, env, ids, *, track_runout=False, custom_collider=None):
        from isaaclab_physx.physics import PhysxManager

        from native_stand.tasks.motion import downhill as d

        risers = (
            None if custom_collider is not None else getattr(env, "motion_downhill_risers", None)
        )
        if track_runout and risers is None:
            raise ValueError("Runout tracking requires downhill tread geometry")
        names = tuple(env.sensor.body_names)
        scene_path = collider_path if custom_collider is None else custom_collider
        row_by_env = {env_id: i for i, env_id in enumerate(ids.cpu().tolist())}
        name_to_column = {name: i for i, name in enumerate(names)}
        paths = {}
        for path in env.sensor.body_physx_view.prim_paths:
            env_id = int(re.search(r"/env_(\d+)/", path)[1])
            if env_id in row_by_env:
                links = name_to_column[path.rsplit("/", 1)[-1]]
                paths[path] = row_by_env[env_id], links, scene_path(env_id)
        expected = {(r, b) for r in range(len(ids)) for b in range(len(names))}
        if {(r, b) for r, b, _ in paths.values()} != expected or len(paths) != len(expected):
            raise RuntimeError("PhysX downhill sensor layout does not match all real links")
        self.view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
            list(paths),
            filter_patterns=[[row[2]] for row in paths.values()],
            max_contact_data_count=16 * len(paths),
        )
        actual = list(self.view.sensor_paths)
        filters = [v if isinstance(v, str) else v[0] for v in self.view.filter_paths]
        if (
            self.view.sensor_count != len(paths)
            or self.view.filter_count != 1
            or set(actual) != paths.keys()
            or filters != [paths[path][2] for path in actual]
        ):
            raise RuntimeError("PhysX downhill contact view is not isolated by lane")
        wheel = [int(i) for i in env.wheel_sensor_ids]
        guide = [i for i, n in enumerate(names) if n.startswith("guide_wheel_")]
        body = [i for i in range(len(names)) if i not in (*wheel, *guide)]
        if len(wheel) != 2 or not body:
            raise RuntimeError("Downhill contact view requires two main wheels and body sensors")
        ordered = {(paths[path][0], paths[path][1]): i for i, path in enumerate(actual)}

        def indices(columns):
            return torch.tensor(
                [[ordered[r, c] for c in columns] for r in range(len(ids))],
                device=env.device,
                dtype=torch.long,
            )

        self.wheel, self.guide, self.body = indices(wheel), indices(guide), indices(body)
        self.track_runout = track_runout
        self.track_gaps = custom_collider is not None
        self.min_gap = None
        self.main_raw = None
        self.runout_load = None
        self.result = torch.zeros(
            len(actual),
            d.MAX_RISERS + 2 + int(track_runout) + int(self.track_gaps),
            device=env.device,
        )
        self._rows = torch.tensor(
            [paths[path][0] for path in actual], device=env.device, dtype=torch.int32
        )
        self._origins = env.scene.env_origins[ids].contiguous()
        # Custom surfaces use raw filtered load and separation only.
        self._risers = (
            torch.zeros_like(ids, dtype=torch.int32).contiguous()
            if risers is None
            else risers[ids].int().contiguous()
        )
        self.rows = wp.from_torch(self._rows)
        self.origins = wp.from_torch(self._origins, dtype=wp.vec3)
        self.risers = wp.from_torch(self._risers)
        self.output = wp.from_torch(self.result)
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
        runout_m = getattr(env, "motion_downhill_runout_m", d.RUNOUT_M)
        self.geometry = (d.RISE_M, d.TREAD_M, d.WIDTH_M, d.APPROACH_M, runout_m, 0.018)
        self.dt = env.physics_dt
        diagnostic = env.motion_matrix_readback if self.track_gaps else env.motion_downhill_readback
        diagnostic["contact_pairs"] = dict(
            filter_count=1,
            sensor_count=len(paths),
            capacity=self.view.max_contact_data_count,
            version="physx_downhill_tread_loads_v1",
            separation_and_point_margin_m=self.geometry[-1],
            includes_only_own_lane=True,
        )
        if track_runout:
            env.motion_downhill_readback["contact_pairs"].update(
                version="physx_downhill_tread_and_runout_loads_v2",
                separate_native_runout=True,
            )

    def read(self):
        force, point, normal, gap, count, start = self.view.get_contact_data(dt=self.dt)
        wp.launch(
            _reduce,
            dim=self.view.sensor_count,
            inputs=[
                force,
                point.view(wp.vec3),
                normal.view(wp.vec3),
                gap,
                count,
                start,
                self.rows,
                self.origins,
                self.risers,
                *self.geometry,
                self.track_runout,
                self.track_gaps,
            ],
            outputs=[self.output],
            device=self.output.device,
            stream=self.stream,
        )
        raw = self.result[:, -1]
        if self.track_gaps:
            self.min_gap = self.result[self.wheel, -2].amin(-1)
            self.main_raw = raw[self.wheel]
        if self.track_runout:
            self.runout_load = self.result[self.wheel, -2]
        wheels = self.result[self.wheel, : -2 if self.track_runout or self.track_gaps else -1]
        body = raw[self.body]
        guide = raw[self.guide]
        invalid = (raw[self.wheel] < 0).any(-1) | (body < 0).any(-1) | (guide < 0).any(-1)
        return wheels, body.amax(-1), guide.clamp_min(0).sum(-1), invalid

    def close(self):
        wp.synchronize_stream(self.stream)
        self.view = None
