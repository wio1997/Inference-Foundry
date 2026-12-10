"""Stage the graph query-width change on a verified cold-64K reference."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from dp_sync_shm import SharedExchange
from prepare_graph_query_readback import BACKEND, render, verify
import prepare_cold64_tail_tokenizer as relocation
from stage_fuseep_batch_validation_formal import digest, read_manifest


PROFILE = 65536
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
ORIGINAL_CHECK = """for name, expected in smoke['overlay_sha256'].items():
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
"""
TRANSITION_CHECK = """transition = json.loads(Path('graph-query-transition.json').read_bytes())
backend = 'a3_backend_candidate.py'
assert smoke['overlay_sha256'][backend] == transition['reference_backend_sha256']
for name, expected in smoke['overlay_sha256'].items():
    if name == backend:
        expected = transition['candidate_backend_sha256']
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
"""


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash, *,
          build_backend=render, verify_backend=verify, run_label="graph-query"):
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == accepted_hash
    relocation.CONTROLS[PROFILE] = (launch_hash, QUALITY)
    relocation.INPUTS_SHA = inputs_hash
    binding = relocation.stage(control, candidate, PROFILE)

    backend = candidate / "overlay/a3_backend_candidate.py"
    assert not backend.is_symlink()
    assert digest(backend) == BACKEND
    changed = []
    proof = {
        "reference_backend_sha256": BACKEND,
        "candidate_backend_sha256": BACKEND,
        "serving_arguments_unchanged": True,
    }
    formal = candidate / "run_sglang_a3_tail_formal.sh"
    if build_backend is not None:
        code = build_backend(backend)
        proof["query_width_checks"] = verify_backend(code)
        pending = backend.with_suffix(".py.next")
        pending.write_text(code)
        pending.replace(backend)
        proof["candidate_backend_sha256"] = digest(backend)
        transition = candidate / "graph-query-transition.json"
        transition.write_text(json.dumps(proof, indent=2) + "\n")
        source = formal.read_text()
        assert source.count(ORIGINAL_CHECK) == 1
        formal.write_text(source.replace(ORIGINAL_CHECK, TRANSITION_CHECK, 1))
        changed.extend((backend, transition, formal))

    shared = candidate / "runtime/dp-sync-shm"
    library = shared / "libdp_sync_shm.so"
    state = shared / "exchange.bin"
    assert digest(library) == LIBRARY
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    assert state.relative_to(candidate).as_posix() not in entries
    state.unlink(missing_ok=True)
    exchange = SharedExchange(library, state, 16, 13, create=True)
    exchange.close()

    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    control_args = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{control_args[-1]} {relocation.FLAG}"
    args[-1] = control_args[-1]
    assert "SGLANG_TASK18_DP_SYNC_SHM=/task/dp-sync-shm" in args
    name = "task18-sglang-cold64-" + run_label + "-" + candidate.name.rsplit(".", 1)[-1]
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = "task18.run=" + name
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(details, indent=2) + "\n")
    for path in (launcher, review, name_file, *changed):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["bash", "-n", str(formal)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {
        **proof,
        "control_accepted_sha256": accepted_hash,
        "control_launch_sha256": launch_hash,
        "candidate_launch_sha256": digest(launcher),
        "frozen_input_files": binding["frozen_input_files"],
        "compile_seed_files": binding["compile_seed_files"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("accepted_sha256")
    parser.add_argument("launch_sha256")
    parser.add_argument("inputs_sha256")
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True),
                           args.accepted_sha256, args.launch_sha256, args.inputs_sha256), indent=2))
