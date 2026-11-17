"""Public export preserves frozen numeric representation and rejects real drift."""

import copy
from dataclasses import replace

import pytest
import torch
from test_iterative_supervision import fixture_job

from native_stand.artifacts.io import file_sha256, read_json, write_json
from native_stand.cli import main
from native_stand.learning.inference import build_actor, spec_for_job

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("changed", [None, "scale", "leg_input", "width", "leg_output", "center"])
def test_cli_export_uses_bound_checkpoint_spec_without_silently_changing_it(tmp_path, changed):
    job = fixture_job(tmp_path)
    contract = job.supervision.student["output_contract"]
    spec = spec_for_job(job, contract)
    # This case tests the full observation contract, so bind that same contract
    # in the supervised run instead of the fixture's abbreviated BC input spec.
    job = replace(job, supervision=replace(job.supervision, student=spec.record()))
    actor = build_actor(spec)
    declared = copy.deepcopy(spec.record())
    declared["input_contract"]["observation"]["wheel_input_scale_rad_s"] = 100
    if changed == "scale":
        declared["input_contract"]["observation"]["wheel_input_scale_rad_s"] = 10
    elif changed == "leg_input":
        declared["input_contract"]["observation"]["leg_input_scale_rad"] = 0.5
    elif changed == "width":
        declared["hidden_dims"] = [16]
    elif changed == "leg_output":
        declared["output_contract"]["leg_halfwidth_rad"] = 0.15
    elif changed == "center":
        declared["output_contract"]["support_offset_table"]["offset_rad"][0][0] += 0.01
    source = tmp_path / "frozen.pt"
    torch.save(
        dict(actor=actor.state_dict(), inference_spec=declared, output_contract=contract), source
    )
    digest = file_sha256(source)
    run = tmp_path / "run"
    write_json(run / "run.json", dict(config=job.as_run_record()))
    destination = tmp_path / "deployment"
    code = main(
        ["export", "--run", str(run), "--checkpoint", str(source), "--output", str(destination)]
    )
    assert file_sha256(source) == digest
    if changed:
        assert code == 2 and not destination.exists()
    else:
        assert code == 0
        manifest = read_json(destination / "manifest.json")
        assert manifest["inference_spec"]["input_contract"] == declared["input_contract"]
        assert (
            type(
                manifest["inference_spec"]["input_contract"]["observation"][
                    "wheel_input_scale_rad_s"
                ]
            )
            is int
        )
        assert manifest["source"]["sha256"] == digest
        exported = torch.load(destination / "actor.pt", weights_only=False)
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(exported["actor"][name], value, rtol=0, atol=0)
        assert exported["inference_spec"] == declared
