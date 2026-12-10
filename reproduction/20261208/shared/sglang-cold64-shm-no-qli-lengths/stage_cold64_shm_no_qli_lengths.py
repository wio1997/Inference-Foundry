"""Bind the tested local mode-3 backend change to the selected 64K launch."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from dp_sync_shm import SharedExchange
import prepare_cold64_tail_tokenizer as relocate
from prepare_c256_skip_unconsumed_lengths import SWITCH, emit, verify_guard
from stage_fuseep_batch_validation_formal import digest, read_manifest


LAUNCH = "b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae"
INPUTS = "a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def stage(control, candidate):
    relocate.CONTROLS[65536] = (LAUNCH, QUALITY)
    relocate.INPUTS_SHA = INPUTS
    binding = relocate.stage(control, candidate, 65536)
    backend = candidate / "overlay/a3_backend_candidate.py"
    components = candidate / "runtime/combined_qli/a3_source_components.py"
    original_backend = digest(backend)
    code = emit(backend, components)
    proof = verify_guard()
    if backend.is_symlink():
        raise ValueError("The staged attention backend must be a private file")
    pending = backend.with_suffix(".py.next")
    pending.write_text(code)
    pending.replace(backend)
    transition = candidate / "qli-overlay-transition.json"
    transition.write_text(json.dumps({"base_sha256": original_backend, "candidate_sha256": digest(backend)}) + "\n")
    formal = candidate / "run_sglang_a3_tail_formal.sh"
    source = formal.read_text()
    original_check = '''for name, expected in smoke['overlay_sha256'].items():
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
'''
    replacement = '''transition = json.loads(Path('qli-overlay-transition.json').read_bytes())
backend = 'a3_backend_candidate.py'
assert smoke['overlay_sha256'][backend] == transition['base_sha256']
for name, expected in smoke['overlay_sha256'].items():
    if name == backend:
        expected = transition['candidate_sha256']
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
'''
    if source.count(original_check) != 1:
        raise ValueError("Inherited smoke source verifier differs from the pinned launcher")
    formal.write_text(source.replace(original_check, replacement, 1))

    shared = candidate / "runtime/dp-sync-shm"
    state = shared / "exchange.bin"
    state.unlink(missing_ok=True)
    exchange = SharedExchange(shared / "libdp_sync_shm.so", state, 16, 13, create=True)
    exchange.close()

    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    original = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{original[-1]} {relocate.FLAG}"
    args[-1] = original[-1]
    assert "SGLANG_QLI_LOCAL_PREPARATION=1" in args
    assert "SGLANG_TASK18_DP_SYNC_SHM=/task/dp-sync-shm" in args
    assert not any(item.startswith(SWITCH + "=") for item in args)
    name_file = candidate / "name"
    name = "task18-sglang-cold64-shm-no-qli-lengths-" + candidate.name.rsplit(".", 1)[-1]
    name_file.write_text(name + "\n")
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = "task18.run=" + name
    at = args.index(IMAGE)
    args[at:at] = ["-e", SWITCH + "=1"]
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    data = json.loads(review.read_bytes())
    data["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(data, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    assert state.relative_to(candidate).as_posix() not in entries
    for path in (launcher, review, name_file, backend, transition, formal):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["bash", "-n", str(formal)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "reference_launch_sha256": binding["reference_launch_sha256"],
            "candidate_launch_sha256": digest(launcher), "candidate_backend_sha256": digest(backend),
            "serving_arguments_unchanged": args[-1] == original[-1],
            "preexisting_shared_scheduler_exchange_enabled": True,
            "frozen_input_files": binding["frozen_input_files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
