"""Stage an isolated static DSpark cost calibration on the pinned 64K runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess


RUNNER_SHA = "32af20516950c822522fd74ec91a78fc9f4a1a35496f401b1a80ae1323190bb5"
PROFILER_SHA = "96246ecf50a1f2b91a6e3b48211fe9d83603af084a1c410dd6fca2e03ec72cff"
PROFILER_MOUNT = "/sgl-workspace/sglang/python/sglang/benchmark/dspark_sps_profiler.py"
CALIBRATION_ENV = {
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_ENABLE_SPS_RECORD": "1",
    "SGLANG_SIMULATE_ACC_LEN": "1.0",
    "SGLANG_TASK18_SPS_EXPECTED_DP": "4",
}
BENCHMARK_START = "printf 'cold-%s-aisbench\\n' \"${profiles[*]}\" >formal.phase\n"
CALIBRATION = r'''printf 'running-dspark-sps-calibration\n' >formal.phase
mkdir -p "$runtime/sps-calibration"
python3 -B - <<'PY' >sps-server-topology.json
import json
from urllib.request import ProxyHandler, build_opener

opener = build_opener(ProxyHandler({}))
with opener.open("http://127.0.0.1:18167/server_info", timeout=30) as response:
    info = json.load(response)
states = info.get("internal_states") or []
payloads = [state.get("dspark_info_record") for state in states]
print(json.dumps({"reported_top_level_dp_size": info.get("dp_size"),
                  "reported_first_state_dp_size": states[0].get("dp_size") if states else None,
                  "recorders": sum(payload is not None for payload in payloads),
                  "states": len(states), "expected_dp_size": 4}, indent=2))
PY
timeout --kill-after=30 1400 docker exec -e no_proxy=127.0.0.1,localhost "$name" \
    python3 -B -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://127.0.0.1:18167 --batch-size 1 2 3 4 \
    --input-len 65536 --temperature 0 --min-steady-steps 24 --min-steady-seconds 3 \
    --ramp-token-slack 2048 --round-timeout 240 --local-tokenizer-path /model \
    --out /task/sps-calibration/dspark-sps.json --no-plot >sps-profiler.log 2>&1
test -s "$runtime/sps-calibration/dspark-sps.json"
test -s "$runtime/sps-calibration/dspark-sps.records.jsonl"
test -s "$runtime/sps-calibration/dspark-sps.rounds.jsonl"
printf 'dspark-sps-calibration-recorded\n' >formal.phase
'''


def render_runner(source):
    if sha256(source).hexdigest() != RUNNER_SHA:
        raise ValueError("Unexpected admitted cold 64K runner")
    text = source.decode()
    if text.count(BENCHMARK_START) != 1:
        raise ValueError("Expected a unique benchmark boundary")
    prefix = text.split(BENCHMARK_START, 1)[0]
    return prefix + CALIBRATION


def add_calibration_env(args):
    entry = args.index("--entrypoint")
    existing = {arg.split("=", 1)[0] for arg in args[:entry] if "=" in arg}
    if existing & CALIBRATION_ENV.keys():
        raise ValueError("The baseline already declares a calibration switch")
    extra = [arg for key, value in CALIBRATION_ENV.items() for arg in ("-e", f"{key}={value}")]
    return args[:entry] + extra + args[entry:]


def render_profiler(source):
    if sha256(source).hexdigest() != PROFILER_SHA:
        raise ValueError("Unexpected native SPS profiler")
    text = source.decode()
    anchor = '    dp_size = int(internal_state.get("dp_size") or 1)\n'
    if text.count(anchor) != 1:
        raise ValueError("Unexpected profiler topology reader")
    text = text.replace(anchor, '''    # Each validated internal state has one DP recorder. The nested state
    # need not expose the serving process's dp_size option.
    import os

    dp_size = len(internal_states)
    expected_dp_size = int(os.environ.get("SGLANG_TASK18_SPS_EXPECTED_DP", dp_size))
    if dp_size != expected_dp_size:
        raise RuntimeError(
            f"Calibration expected {expected_dp_size} DP recorders; received {dp_size}."
        )
    declared_dp_size = info.get("dp_size")
    if declared_dp_size is not None and int(declared_dp_size) != dp_size:
        logger.warning(
            "/server_info declares dp_size=%s; using %d validated recorders for the SPS sweep.",
            declared_dp_size, dp_size,
        )
''', 1)
    compile(text, PROFILER_MOUNT, "exec")
    return text


def stage(control, candidate, profiler_source):
    from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_control

    proof = clone_control(control, candidate, ACCEPTED, LAUNCH, INPUTS,
                          build_backend=None, run_label="dspark-sps")
    profiler = candidate / "overlay/task18_dspark_sps_profiler.py"
    profiler.write_text(render_profiler(profiler_source.read_bytes()))
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    new_args = add_calibration_env(args)
    entry = new_args.index("--entrypoint")
    new_args[entry:entry] = ["-v", f"{profiler.resolve()}:{PROFILER_MOUNT}:ro"]
    assert new_args[-1] == args[-1]
    launch.write_text(shlex.join(new_args) + "\n")

    original_runner = candidate / "run_sglang_a3_tail_formal.sh"
    runner = candidate / "run_sps_calibration.sh"
    runner.write_text(render_runner(original_runner.read_bytes()))
    review = candidate / "launch-review.json"
    data = json.loads(review.read_bytes())
    data["formal_launch_sha256"] = sha256(launch.read_bytes()).hexdigest()
    review.write_text(json.dumps(data, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (launch, runner, review, profiler):
        entries[file.relative_to(candidate).as_posix()] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())))
    subprocess.run(["bash", "-n", str(runner)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": entries[launch.name], "calibration_runner_sha256": entries[runner.name],
            "calibration_env": CALIBRATION_ENV, "formal_scoring_eligible": False,
            "profiler_source_sha256": PROFILER_SHA, "profiler_sha256": sha256(profiler.read_bytes()).hexdigest(),
            "profile_context_tokens": 65536, "batch_sizes_per_dp": [1, 2, 3, 4]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("profiler_source", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
