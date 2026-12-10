"""Preserve the admitted backend and replace the scoring block with a token replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from probe_cold64_greedy_replay import serialized_prompt
from stage_fuseep_batch_validation_formal import digest, read_manifest
from stage_graph_query_readback import stage


CONTROL = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
LAUNCH = "b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae"
INPUTS = "a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9"
FORMAL = "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92"
TAIL = "aedd439e61c11c8a162372a076f592b66a9725b82cf1624786492687d9719bd6"
START = r"""printf 'cold-%s-aisbench\n' "${profiles[*]}" >formal.phase"""
NEXT = r"""for profile in "${profiles[@]}"; do
    printf '%sk-fixed-answers\n'"""
DIAGNOSTIC = r"""printf 'cold64-greedy-token-replay\n' >formal.phase
timeout --kill-after=20 900 docker exec -e no_proxy=127.0.0.1,localhost "$name" \
    python3 -B /task/greedy-replay/probe_cold64_greedy_replay.py /task/greedy-replay/fixtures.json \
    /task/greedy-replay/samples.jsonl >greedy-replay.json.next
mv -- greedy-replay.json.next greedy-replay.json
"""


def fixtures(control):
    receipt, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(receipt) == CONTROL
    data = json.loads(receipt.read_bytes())
    formal, = (row for row in data["phase_checks"] if row["phase"] == "formal")
    details = (receipt.parent / formal["details"]).resolve(strict=True)
    details.relative_to(receipt.parent)
    assert digest(details) == formal["details_sha256"]
    prompts = {}
    for row in map(json.loads, details.read_bytes().splitlines()):
        assert row["input_tokens"] == 65536 and row["success"]
        prompt = row["input"]
        assert isinstance(prompt, str)
        prompts[sha256(serialized_prompt(prompt)).hexdigest()] = prompt
    assert len(prompts) == 32 and TAIL in prompts
    companion = min(key for key in prompts if key != TAIL)
    return {"control_accepted_sha256": CONTROL,
            "prompts": [{"input_sha256": key, "text": prompts[key]} for key in (TAIL, companion)]}


def prepare(control, candidate):
    proof = stage(control, candidate, CONTROL, LAUNCH, INPUTS, build_backend=None, run_label="greedy-replay")
    assert proof["candidate_backend_sha256"] == proof["reference_backend_sha256"]
    probe_dir = candidate / "runtime/greedy-replay"
    probe_dir.mkdir(mode=0o700)
    probe = probe_dir / "probe_cold64_greedy_replay.py"
    shutil.copyfile(Path(__file__).with_name(probe.name), probe)
    fixture_file = probe_dir / "fixtures.json"
    fixture = fixtures(control)
    fixture_file.write_text(json.dumps(fixture))

    execution = candidate / "run_sglang_a3_tail_formal.sh"
    assert digest(execution) == FORMAL
    # Use the actual shell text, including its literal printf escapes.
    source = execution.read_text()
    start, end = source.index(START), source.index(NEXT)
    assert source.count(START) == source.count(NEXT) == 1 and start < end
    execution.write_text(source[:start] + DIAGNOSTIC + source[end:])
    manifest = candidate / "inputs.sha256"
    lines = read_manifest(manifest)
    for path in (probe, fixture_file, execution):
        lines[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{lines[k]}  {k}\n" for k in sorted(lines)))
    subprocess.run(["bash", "-n", execution.name], cwd=candidate, check=True)
    subprocess.run(["sha256sum", "--check", "--quiet", "--strict", manifest.name], cwd=candidate, check=True)
    return {
        **proof,
        "scope": "No change to serving arguments, backend or initial assets. "
                 "The diagnostic harness records native greedy responses outside formal scoring.",
        "prompt_sha256": [row["input_sha256"] for row in fixture["prompts"]],
        "reference_harness_sha256": FORMAL,
        "diagnostic_harness_sha256": digest(execution),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.control.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
