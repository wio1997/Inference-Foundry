"""Prepare a cold-64K width check with explicit KV capacity headroom."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from prepare_wide48_readiness_recovery import recover
from rebind_staged_wide48_owner import AFTER, BEFORE, SOURCE, patched

BASELINE_CAP = 1_100_000
CANDIDATE_CAP = 800_000
PAGE_TOKENS = 128
DPS = 4
SERVER_BATCH = 16
INPUT_TOKENS = 65_536
OUTPUT_TOKENS = 1_024
CAP_FLAG = "--max-total-tokens"
OOM_TRACE_SHA = "5d36bfc013ec476a8cf195f9521ac6b2f04047b44ea013ae42ffac296f5d3fcd"
RUNTIME_EXPERT = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
QLI_SOURCE = "runtime/combined_qli/qli_local_preparation.py"
QLI_RUNTIME = "/task/combined_qli/qli_local_preparation.py"
QLI_BEFORE = "d212058f2b328fa3e8cd7cde629b2edef4c298fc870cb9ffe34dad8ca1944f44"
QLI_AFTER = "0c9b47c04fe0aa26815b1437d2b2ffc59dbac23441139b0d1077f8e395395dc9"
OLD_MARKER = """    key = (partition.tp_rank, plan.ratio, mode)
    if plan.total_rows == 12288 and key not in _WIDE_REPORTED:
        _WIDE_REPORTED.add(key)
        logging.getLogger(__name__).info('TASK18_WIDE48_QLI rank=%d ratio=%d mode=%d rows=3072', *key)
"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_capacity(command):
    words = shlex.split(command)
    arguments = shlex.split(words[-1])
    assert arguments.count(CAP_FLAG) == 1
    i = arguments.index(CAP_FLAG)
    assert int(arguments[i + 1]) == BASELINE_CAP
    assert int(arguments[arguments.index("--dp-size") + 1]) == DPS
    assert int(arguments[arguments.index("--max-running-requests") + 1]) == SERVER_BATCH
    # All C16 in one DP would be scheduler-invalid independently of this limit.
    # Check the configured per-DP concurrency and bounded page alignment.
    rounded_capacity = CANDIDATE_CAP // PAGE_TOKENS * PAGE_TOKENS
    batch_tokens = (SERVER_BATCH // DPS) * (INPUT_TOKENS + OUTPUT_TOKENS)
    assert rounded_capacity >= batch_tokens
    old = f"{CAP_FLAG} {BASELINE_CAP}"
    assert words[-1].count(old) == 1
    words[-1] = words[-1].replace(old, f"{CAP_FLAG} {CANDIDATE_CAP}", 1)
    assert shlex.split(words[-1]) == arguments[:i+1] + [str(CANDIDATE_CAP)] + arguments[i+2:]
    return shlex.join(words) + "\n"


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def preserve_qli_key(path):
    if digest(path) == QLI_BEFORE:
        source = path.read_text()
        assert source.count(OLD_MARKER) == 1
        updated = source.replace(OLD_MARKER, OLD_MARKER.replace("key", "marker"), 1)
        assert sha256(updated.encode()).hexdigest() == QLI_AFTER
        compile(updated, path.name, "exec")
        path.write_text(updated)
    assert digest(path) == QLI_AFTER


def stage(previous, failed, output, archive, data, model, reference):
    failed_run = json.loads((failed / "fresh-wide48-pair.json").read_bytes())
    failed_arm = (failed / failed_run["wide_stage"]).resolve(strict=True)
    assert failed_arm.is_relative_to(failed)
    assert (failed_arm / "formal.exit").read_text().strip() == "1"
    trace = failed_arm / "runtime/baseline/sglang/server.log"
    assert digest(trace) == OOM_TRACE_SHA
    server_text = trace.read_text(errors="replace")
    assert "Tried to allocate 482.00 MiB" in server_text
    assert "engram_npu_uva.py" in server_text
    proof = recover(previous, output, archive, data, model, reference)
    arm = (output / proof["wide_stage"]).resolve(strict=True)
    launch = arm / "launch.sh"
    assert digest(launch) == proof["wide_launch_sha256"]
    launch.write_text(replace_capacity(launch.read_text()))
    review = arm / "launch-review.json"
    launch_review = json.loads(review.read_bytes())
    launch_review["formal_launch_sha256"] = digest(launch)
    dump(review, launch_review)
    owner = arm / SOURCE
    if digest(owner) == BEFORE:
        owner.write_bytes(patched(owner.read_bytes()))
    assert digest(owner) == AFTER
    qli = arm / QLI_SOURCE
    preserve_qli_key(qli)
    runner = arm / "run_sglang_a3_tail_formal.sh"
    runner_text = runner.read_text()
    ready = 'python3 -B "$recipe/check_ready.py" --engine sglang --container "$name" >ready.json\n'
    assert runner_text.count(ready) == 1
    readback = (f'docker exec "$name" sha256sum {RUNTIME_EXPERT} >expert-actual.sha256\n'
                f'[[ $(cut -d\' \' -f1 expert-actual.sha256) == {AFTER} ]]\n'
                f'docker exec "$name" sha256sum {QLI_RUNTIME} >qli-preparation-actual.sha256\n'
                f'[[ $(cut -d\' \' -f1 qli-preparation-actual.sha256) == {QLI_AFTER} ]]\n')
    runner.write_text(runner_text.replace(ready, ready + readback, 1))
    manifest = arm / "inputs.sha256"
    pins = {path.strip(): checksum for checksum, path in
            (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    pins.update({p.relative_to(arm).as_posix(): digest(p) for p in (launch, review, owner, qli, runner)})
    manifest.write_text("".join(f"{pins[path]}  {path}\n" for path in sorted(pins)))
    wide_proof = arm / "wide48-proof.json"
    arm_proof = json.loads(wide_proof.read_bytes())
    capacity = {"prior_launch_token_cap": BASELINE_CAP, "candidate_launch_token_cap": CANDIDATE_CAP,
                "failed_server_log_sha256": OOM_TRACE_SHA, "input_tokens": INPUT_TOKENS,
                "output_tokens": OUTPUT_TOKENS, "client_concurrency": SERVER_BATCH,
                "scope": "Cold 64K viability with additional KV headroom before cap-matched comparison."}
    arm_proof.update(formal_launch_sha256=digest(launch), input_manifest_sha256=digest(manifest),
                     kv_capacity_experiment=capacity)
    arm_proof["rendered_sources"][SOURCE] = AFTER
    arm_proof["rendered_sources"][QLI_SOURCE] = QLI_AFTER
    dump(wide_proof, arm_proof)
    proof.update(wide_launch_sha256=digest(launch), kv_capacity_experiment=capacity)
    proof["wide_sources"][SOURCE] = AFTER
    proof["wide_sources"][QLI_SOURCE] = QLI_AFTER
    dump(output / "fresh-wide48-pair.json", proof)
    subprocess.run(["bash", "-n", launch.name], check=True, cwd=arm)
    subprocess.run(["bash", "-n", runner.name], check=True, cwd=arm)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], check=True, cwd=arm)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "failed", "output", "archive", "data", "model", "reference"):
        parser.add_argument(key, type=Path)
    print(json.dumps(stage(**{key: path.resolve(strict=True) for key, path in vars(parser.parse_args()).items()}),
                     indent=2))
