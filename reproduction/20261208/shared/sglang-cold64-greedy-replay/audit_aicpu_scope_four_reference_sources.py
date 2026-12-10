"""Check the scoped AllReduce patch against the four adopted cold-run sources."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex

from stage_cold64_layer_replay import (
    DESTINATION, HC_ROW, IMAGE, MODEL, bind_aicpu_row_group, bind_hc_reduce_scatter,
    bind_row_group_initialization, bind_wo_b_partial, digest,
)


REFERENCES = {
    32768: (473.05954839020836, "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"),
    65536: (390.98719224296906, "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"),
    131072: (259.16620909749037, "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"),
    262144: (150.9603200084194, "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96"),
}


def source_paths(stage, args):
    model_arg, = (token for token in args if token.endswith(f":{DESTINATION}:ro"))
    model = Path(model_arg.split(":")[0])
    value, = (token.removeprefix("PYTHONPATH=") for token in args if token.startswith("PYTHONPATH="))
    for directory in value.split(":"):
        prefix = Path(directory)
        if prefix.is_relative_to("/task"):
            hc = stage / "runtime" / prefix.relative_to("/task") / "hc_row_shard.py"
            if hc.is_file():
                return model, hc
    raise ValueError("The staged PYTHONPATH does not resolve HC row sharding")


def inspect(profile, stage):
    target, quality = REFERENCES[profile]
    assert (stage / "formal.exit").read_text().strip() == "0"
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    row, = (p for p in json.loads(accepted.read_bytes())["phase_checks"]
            if p["phase"] == "formal" and p["input_tokens"] == profile)
    assert row["successful"] == 32 and row["output_tokens"] == 1024 and row["max_concurrency"] == 16
    assert row["exact_actual_inputs_match_shared_dataset"]
    assert math.isclose(float(row["output_tokens_per_s"]), target, abs_tol=0.001)
    fixed = stage / f"fixed-answer-{profile}.json"
    assert digest(fixed) == quality
    launcher = stage / "launch.sh"
    args = shlex.split(launcher.read_text())
    assert IMAGE in args
    model, hc = source_paths(stage, args)
    model_pin, hc_pin = digest(model), digest(hc)
    startup = shlex.split(args[-1])
    dp_size = int(startup[startup.index("--dp-size") + 1])
    tp_size = int(startup[startup.index("--tp-size") + 1])
    allowed_relocation = {"launch.sh", "launch-review.json", "name", "run_sglang_a3_tail_formal.sh"}
    original, effective = (
        {name.removeprefix("./"): pin
         for pin, name in (line.split(maxsplit=1) for line in (stage / file).read_text().splitlines())}
        for file in ("transfer-files.sha256", "inputs.sha256")
    )
    overrides = {name: {"transfer": original[name], "effective": effective[name]}
                 for name in sorted((original.keys() & effective.keys()) - allowed_relocation)
                 if original[name] != effective[name]}
    result = {
        "input_tokens": profile, "selected_output_tps": target, "accepted_sha256": digest(accepted),
        "fixed_answer_sha256": quality, "launch_sha256": digest(launcher),
        "model_sha256": model_pin, "hc_row_sha256": hc_pin, "hc_row_directory": hc.parent.name,
        "dp_size": dp_size, "tp_size": tp_size, "matches_cold64_source_pins": (model_pin, hc_pin) == (MODEL, HC_ROW),
        "process_aiv": "HCCL_OP_EXPANSION_MODE=AIV" in args,
        "hc_row_enabled": "SGLANG_NPU_MHC_ROW_SHARD=1" in args,
        "frozen_input_manifest_sha256": digest(stage / "inputs.sha256"),
        "transfer_input_overrides": overrides,
    }
    try:
        model_source = bind_row_group_initialization(bind_wo_b_partial(model.read_text()))
        hc_source = bind_aicpu_row_group(bind_hc_reduce_scatter(hc.read_text(), diagnostics=False), all_reduce=True,
                                      diagnostics=False)
        compile(model_source, model.name, "exec")
        compile(hc_source, hc.name, "exec")
    except (AssertionError, ValueError, SyntaxError) as error:
        result["patch_compiles"] = False
        result["incompatible_anchor"] = str(error)
    else:
        result["patch_compiles"] = True
        result["candidate_model_sha256"] = sha256(model_source.encode()).hexdigest()
        result["candidate_hc_row_sha256"] = sha256(hc_source.encode()).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs=4, type=Path, metavar="STAGE")
    args = parser.parse_args()
    profiles = [inspect(profile, stage.resolve(strict=True)) for profile, stage in zip(REFERENCES, args.stages)]
    print(json.dumps({"profiles": profiles, "scope": "Host source preflight of adopted runs, no staged model execution."},
                     indent=2))
