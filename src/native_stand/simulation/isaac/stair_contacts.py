"""Read actual PhysX stair contact pairs on the existing 1 ms device clock."""

from __future__ import annotations

import re

import torch
import warp as wp


@wp.kernel
def _stair_pair_loads(
    forces: wp.array2d(dtype=wp.float32),
    points: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    separation: wp.array2d(dtype=wp.float32),
    counts: wp.array2d(dtype=wp.uint32),
    starts: wp.array2d(dtype=wp.uint32),
    rows: wp.array(dtype=wp.int32),
    destinations: wp.array(dtype=wp.int32),
    origins: wp.array(dtype=wp.vec3),
    edges: wp.array(dtype=wp.float32),
    rises: wp.array(dtype=wp.float32),
    depth: float,
    normal_min: float,
    margin: float,
    max_separation: float,
    result: wp.array2d(dtype=wp.float32),
):
    i = wp.tid()
    row = rows[i]
    dst = destinations[i]
    origin = origins[row]
    edge = edges[row]
    top = origin[2] + rises[row]
    start = wp.int32(starts[i, 0])
    count = wp.int32(counts[i, 0])
    up = wp.float32(0.0)
    wall = wp.float32(0.0)
    total = wp.float32(0.0)
    audit = result.shape[1] > 3
    raw_total = wp.float32(0.0)
    raw_wall = wp.float32(0.0)
    raw_up = wp.float32(0.0)
    vector = wp.vec3(0.0, 0.0, 0.0)
    if count > 0 and (start < 0 or count > forces.shape[0] - start):
        total = -1.0  # Invalid buffer range; never give positive contact credit for it.
    else:
        for j in range(count):
            k = start + j
            force = forces[k, 0]
            gap = separation[k, 0]
            if audit and force > 0.0:
                raw_total += force
                n = normals[k]
                if result.shape[1] == 10:
                    vector += force * n
                if n[1] <= -normal_min:
                    raw_wall -= force * n[1]
                if n[2] >= normal_min:
                    raw_up += force * n[2]
            if force > 0.0 and wp.abs(gap) <= max_separation:
                p = points[k]
                n = normals[k]
                if wp.abs(p[0] - origin[0]) <= 2.5 + margin:
                    total += force
                    if (
                        n[2] >= normal_min
                        and n[2] > wp.abs(n[1])
                        and wp.abs(p[2] - top) <= margin
                        and p[1] >= edge - margin
                        and p[1] <= edge + depth + margin
                    ):
                        up += force * n[2]
                    elif (
                        n[1] <= -normal_min
                        and wp.abs(p[1] - edge) <= margin
                        and p[2] >= origin[2] - margin
                        and p[2] <= top + margin
                    ):
                        wall -= force * n[1]
    result[dst, 0] = up
    result[dst, 1] = wall
    result[dst, 2] = total
    if audit:
        result[dst, 3] = raw_total
        result[dst, 4] = raw_wall
        result[dst, 5] = raw_up
        result[dst, 6] = wp.float32(count)
    if result.shape[1] == 10:
        result[dst, 7] = vector[0]
        result[dst, 8] = vector[1]
        result[dst, 9] = vector[2]


class StairContactPairs:
    """Filter each sensor against exactly its own step, never the approach slab."""

    def __init__(
        self,
        env,
        config,
        *,
        wheels_only=False,
        second=False,
        audit=False,
        vectors=False,
        approach=False,
    ):
        from isaaclab_physx.physics import PhysxManager

        self.env = env
        self.config = config
        stair_ids = set(env.motion_stair_rows.nonzero(as_tuple=True)[0].cpu().tolist())
        names = {name: i for i, name in enumerate(env.sensor.body_names)}
        self.num_bodies = len(names)
        bodies = set(env.wheel_sensor_ids) if wheels_only else set(names.values())
        paths = {}
        for path in env.sensor.body_physx_view.prim_paths:
            row = int(re.search(r"/env_(\d+)/", path)[1])
            if row in stair_ids:
                body = names[path.rsplit("/", 1)[-1]]
                if body in bodies:
                    paths[path] = row, body
        if set(paths.values()) != {(r, b) for r in stair_ids for b in bodies}:
            raise RuntimeError("Stair contact sensors are missing stage body identities")

        part = "approach" if approach else "step_2" if second else "step"

        def step(row):
            return f"/World/MotionStairs/row_{row}/{part}"

        views = PhysxManager.get_physics_sim_view()
        self.view = views.create_rigid_contact_view(
            list(paths),
            filter_patterns=[[step(row)] for row, _ in paths.values()],
            max_contact_data_count=8 * len(paths),
        )
        actual = list(self.view.sensor_paths)
        if (
            self.view.sensor_count != len(paths)
            or self.view.filter_count != 1
            or set(actual) != paths.keys()
        ):
            raise RuntimeError("PhysX stair contact view is missing one-to-one filtered pairs")
        filters = [
            value if isinstance(value, str) else value[0] for value in self.view.filter_paths
        ]
        if filters != [step(paths[path][0]) for path in actual]:
            raise RuntimeError("PhysX stair contact view filter identity differs")

        def index(values):
            return wp.from_torch(torch.tensor(values, device=env.device, dtype=torch.int32))

        self.rows = index([paths[path][0] for path in actual])
        self.destinations = index(
            [paths[path][0] * self.num_bodies + paths[path][1] for path in actual]
        )
        origin = env.scene.env_origins
        edge = env.motion_stair_edges
        self.depth = getattr(env, "motion_stair_first_depth", 5.0)
        if second:
            edge = edge + self.depth
            origin = origin.clone()
            origin[:, 2] += env.motion_stair_rise
            self.depth = env.motion_stair_second_depth
            if not self.depth:
                raise ValueError("Second riser contact view requires a second collider")
        self.origin = wp.from_torch(origin.contiguous(), dtype=wp.vec3)
        self.edge = wp.from_torch(edge.contiguous())
        self.rise = wp.from_torch(env.motion_stair_rise.contiguous())
        columns = 10 if vectors else 7 if audit else 3
        self.result = torch.zeros((env.num_envs * self.num_bodies, columns), device=env.device)
        self.pairs = self.result.view(env.num_envs, self.num_bodies, columns)
        self.output = wp.from_torch(self.result)
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
        readback_key = (
            "approach_contact_pairs"
            if approach
            else "second_contact_pairs"
            if second
            else "contact_pairs"
        )
        env.motion_stair_readback[readback_key] = dict(
            sensor_count=len(paths),
            filter_count=1,
            capacity=self.view.max_contact_data_count,
            version="physx_step_patch_load_v1",
            geometry=config,
            includes_approach_slab=approach,
            wheels_only=wheels_only,
        )

    def read(self):
        force, point, normal, separation, count, start = self.view.get_contact_data(
            dt=self.env.physics_dt
        )
        cfg = self.config
        wp.launch(
            _stair_pair_loads,
            dim=self.view.sensor_count,
            inputs=[
                force,
                point.view(wp.vec3),
                normal.view(wp.vec3),
                separation,
                count,
                start,
                self.rows,
                self.destinations,
                self.origin,
                self.edge,
                self.rise,
                self.depth,
                cfg["normal_min"],
                cfg["point_margin_m"],
                cfg["separation_m"],
            ],
            outputs=[self.output],
            device=self.output.device,
            stream=self.stream,
        )
        return self.pairs[..., :3].unbind(-1)

    def close(self):
        wp.synchronize_stream(self.stream)
        self.view = None
