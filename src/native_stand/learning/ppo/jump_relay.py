"""Load a same-contract Actor mean into a fresh PPO learner for the timed relay."""

from pathlib import Path

from native_stand.learning.inference import InferenceSpec, from_source
from native_stand.tasks.jump import relay

from . import assembly


def bootstrap_actor(job, source):
    init = job.initialization
    if (
        init.mode != "actor_only"
        or not relay.tuck_course(job)
        or source.sha256 != init.sha256
        or Path(source.path).resolve() != init.checkpoint.resolve()
    ):
        raise ValueError("Jump relay needs its declared Actor source")
    payload = source.payload
    if {
        "critic",
        "optimizer",
        "training_rng",
        "rng",
        "CUDA_rng",
        "runtime_state",
        "execution_state",
    } & payload.keys() or payload.get("inference_spec") is None:
        raise ValueError("Jump relay bootstrap must contain only the declared inference Actor")
    # Historical BC serialized critic_dim inside the observation record even
    # though the Actor does not read it. All actual Actor semantics still match.
    observation = dict(job.as_run_record()["observation"], critic_dim=relay.CRITIC_DIM)
    expected = InferenceSpec(
        "tanh",
        relay.ACTOR_DIM,
        job.model.actor_hidden_dims,
        job.action.dim,
        dict(version=relay.INTERFACE, observation=observation),
        relay.contract(job),
    )
    loaded = from_source(source, expected)
    if any(not value.isfinite().all() for value in loaded.actor.state_dict().values()):
        raise ValueError("Nonfinite Jump relay bootstrap Actor")
    return loaded.actor


def build_policy(job, observations, *, device="cpu", source=None):
    actor = assembly.build_actor(job)
    if job.initialization.mode == "actor_only":
        if source is None:
            raise ValueError("Missing declared Jump relay Actor")
        if (
            "optimizer" not in source.payload
            or source.path == job.initialization.checkpoint.resolve()
        ):
            # Same-run full resume is verified and restored by the common engine.
            # A fresh fit only copies the MLP, keeping the declared PPO std.
            actor.mlp.load_state_dict(bootstrap_actor(job, source).mlp.state_dict(), strict=True)
    result = assembly.assemble_ppo(
        actor, assembly.build_critic(job), observations, job, device=device
    )
    return dict(
        ppo=result,
        observation_keys=dict(
            actor=assembly.ACTOR_KEY, critic=assembly.CRITIC_KEY, action_valid=assembly.CONTROL_KEY
        ),
        action_valid_key=assembly.CONTROL_KEY,
    )
