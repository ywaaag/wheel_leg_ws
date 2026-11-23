"""Development-only paired controller handoff on the existing vM1 MuJoCo player."""

from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json, write_json, write_json_new

VERSION = "stair_atomic_mujoco_handoff_v1"


def _inputs(cfg):
    from native_stand.simulation.motion_replication_probe import STAIR_SPEED2_VERSION

    probe = cfg["motion_probe"]
    motion = read_json(probe["path"])
    package = Path(cfg["candidate"]["path"])
    if (
        file_sha256(probe["path"]) != probe["sha256"]
        or motion["version"] != STAIR_SPEED2_VERSION
        or file_sha256(package / "manifest.json") != cfg["candidate"]["manifest_sha256"]
    ):
        raise ValueError(
            "Explicit SHA-bound MuJoCo Stair baseline and Stair deployment package required"
        )
    manifest = read_json(package / "manifest.json")
    stair = manifest["execution"]["stair"]
    if (
        stair["task"] != "stair"
        or motion["actor"]["sha256"] != stair["approach"]["model"]["sha256"]
        or manifest["inference_spec"]["kind"] != "stair_atomic_physical"
    ):
        raise ValueError("MuJoCo diagnostic must reuse the same frozen approach and atomic Stair")
    return motion, package, manifest


def plan(cfg):
    motion, _package, manifest = _inputs(cfg)
    return dict(
        version=VERSION,
        command="sim2sim",
        writes=False,
        starts_engine=False,
        actor_sha256=manifest["source"]["sha256"],
        motion_sha256=motion["actor"]["sha256"],
        cases=[c["name"] for c in motion["cases"]],
        physical_equivalence_claimed=False,
        capability_accepted=False,
        hardware="NOT_RUN",
    )


class _StepHandoff:
    def __init__(self, run):
        import numpy as np
        import torch

        from native_stand.tasks.stair.atomic import task_vector

        self.run = run
        self.task = task_vector(torch.empty(0)).numpy().astype(np.float32)
        self.impact_tick = None
        self.entry = None
        self.actions = 0
        self.first = None

    def observe(self, player):
        from native_stand.simulation.stair_scene import physical_snapshot

        if (
            self.impact_tick is None
            and physical_snapshot(player)["main_wheel_riser_contact_N"] >= 5
        ):
            self.impact_tick = player.execution.tick

    def select(self, player, observation):
        import numpy as np

        if self.impact_tick is None:
            return None
        executor = player.execution
        if self.entry is None:
            self.entry = executor.core.adopted.copy()
            executor.lower[[2, 5]] = -100
            executor.upper[[2, 5]] = 100
        obs = observation.copy()
        obs[22:] = self.task
        mean, target = np.empty(6, np.float32), np.empty(6, np.float32)
        if self.run(obs, mean, target):
            raise ValueError("Stair C Actor rejected the real MuJoCo observation")
        self.actions += 1
        fraction = min(1.0, self.actions / 3)
        output = self.entry + fraction * (target - self.entry)
        if self.first is None:
            self.first = dict(
                impact_tick=self.impact_tick,
                first_policy_tick=executor.tick,
                actual_previous=self.entry.tolist(),
                actor_physical=target.tolist(),
                blended_request=output.tolist(),
                previous_columns=obs[16:22].tolist(),
            )
        return "Stair", obs, mean, output


def run(cfg, output):
    import ctypes

    import numpy as np

    from native_stand.artifacts.deployment import verify_package
    from native_stand.simulation.motion_replication_probe import from_file

    motion, package, manifest = _inputs(cfg)
    verify_package(package)
    library = ctypes.CDLL(str(package.resolve() / "stair_actor_host.so"))
    call = library.StairActorPhysical
    array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    call.argtypes = [array, array, array]
    call.restype = ctypes.c_int
    destination = Path(output or cfg["output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    cases = [c for c in motion["cases"] if c["stair_trial"]]
    if not cases:
        raise ValueError("Explicit real single-step MuJoCo case required")
    proto = destination.with_suffix(".motion_probe.json")
    write_json_new(proto, {**motion, "cases": cases, "output": str(destination.with_suffix(""))})
    controllers = {}

    def factory(case):
        controllers[case["name"]] = _StepHandoff(call)
        return controllers[case["name"]]

    raw = from_file(proto, diagnostic_controller_factory=factory)
    result = plan(cfg)
    result.update(
        writes=True,
        starts_engine=True,
        comparison_scope="vM1 MuJoCo engineering replay only",
        old_motion_score_is_not_stair_acceptance=True,
        return_to_motion="NOT_RUN",
        cases=[
            dict(case=k, impact_tick=c.impact_tick, control_ticks=c.actions, first=c.first)
            for k, c in controllers.items()
        ],
        probe=raw,
    )
    write_json(destination, result)
    return result
