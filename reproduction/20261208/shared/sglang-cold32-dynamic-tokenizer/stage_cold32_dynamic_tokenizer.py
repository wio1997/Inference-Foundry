"""Stage batching for the native tokenizer against an admitted cold-32K launch."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from dp_sync_shm import SharedExchange
from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


LAUNCH = "48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6"
INPUTS = "13db06bad00ebed6516f4cf8f2e5a11336bcccfd0f06eb1bd139985ca7a6c95c"
ACCEPTED = "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c"
QUALITY = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"
CPU_PROOF = "327397afabf60a32e5837a40b9cb57513e7723e96d63b07416e8707489b26a64"
SHARED_EXCHANGE = "SGLANG_TASK18_DP_SYNC_SHM=/task/dp-sync-shm"
CPU_LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
FLAG = "--enable-dynamic-batch-tokenizer"


def stage(control, candidate, proof, launch_sha, inputs_sha, accepted_sha):
    assert not any(candidate.iterdir())
    assert (control / "formal.exit").read_text().strip() == "0"
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    pins = {control / "launch.sh": launch_sha, control / "inputs.sha256": inputs_sha,
            accepted: accepted_sha, control / "fixed-answer-32768.json": QUALITY, proof: CPU_PROOF}
    assert all(digest(path) == value for path, value in pins.items())
    fixture = json.loads(proof.read_bytes())
    assert fixture["exact_token_ids_for_all_texts"] and fixture["requests"] == 16
    assert fixture["input_tokens_per_request"] == 32768 and not fixture["torch_npu_backend_loaded"]
    original = shlex.split((control / "launch.sh").read_text())
    engine = shlex.split(original[-1])
    assert FLAG not in engine and "--skip-tokenizer-init" not in engine
    mapping_flag = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(arg[len(mapping_flag):]).relative_to("/task") for arg in original if arg.startswith(mapping_flag))
    output = Path(json.loads((control / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    files, seeds = immutable_inputs(control, candidate, original, output)

    if SHARED_EXCHANGE in original:
        shared = candidate / "runtime/dp-sync-shm"
        library = shared / "libdp_sync_shm.so"
        assert digest(library) == CPU_LIBRARY
        state = shared / "exchange.bin"
        assert state.relative_to(candidate).as_posix() not in read_manifest(candidate / "inputs.sha256")
        state.unlink(missing_ok=True)
        exchange = SharedExchange(library, state, 16, 13, create=True)
        exchange.close()

    args = original.copy()
    for i, item in enumerate(original[1:], 1):
        if original[i - 1] != "-v":
            continue
        host, dest, *mode = item.split(":")
        source = Path(host)
        if source.is_relative_to(control):
            copy = candidate / source.relative_to(control)
            if source.is_dir():
                copy.mkdir(parents=True, exist_ok=True)
            copy.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(copy), dest, *mode))
    name = "task18-sglang-cold32-tokenizer-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = "task18.run=" + name
    args[-1] = original[-1] + " " + FLAG
    assert shlex.split(args[-1]) == engine + [FLAG]

    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    review_file = candidate / "launch-review.json"
    review = json.loads(review_file.read_bytes())
    review["formal_launch_sha256"] = digest(launcher)
    review_file.write_text(json.dumps(review, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (launcher, name_file, review_file):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {"input_tokens": 32768, "control_accepted_phases_sha256": accepted_sha,
            "control_launch_sha256": launch_sha, "candidate_launch_sha256": digest(launcher),
            "native_serving_flag": FLAG, "shared_scheduler_exchange": SHARED_EXCHANGE in original,
            "cpu_tokenizer_proof_sha256": CPU_PROOF, "frozen_inputs": files, "compile_seeds": seeds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "proof"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--launch-sha256", default=LAUNCH)
    parser.add_argument("--inputs-sha256", default=INPUTS)
    parser.add_argument("--accepted-sha256", default=ACCEPTED)
    args = parser.parse_args()
    print(json.dumps(stage(*(p.resolve(strict=True) for p in (args.control, args.candidate, args.proof)),
                           args.launch_sha256, args.inputs_sha256, args.accepted_sha256), indent=2))
