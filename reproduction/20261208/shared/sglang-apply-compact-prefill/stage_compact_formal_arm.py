"""Bind the compact option to a fresh, already verified cold-64K standby arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_compact_prefill import BACKEND, FLAG, PINS, render


LOCAL_FLAG = "SGLANG_TASK18_LOCAL_PREFILL_QUERY=1"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def digest(path):
    with path.open("rb") as source:
        result = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def stage(root):
    candidate = root / "candidate"
    binding = json.loads((root / "peer-rebind.json").read_bytes())
    launch_path = candidate / "launch.sh"
    manifest = candidate / "inputs.sha256"
    previous = binding["candidate"]["rebound_launch_sha256"]
    assert not any((candidate / name).exists() for name in ("formal.phase", "formal.exit", "compact-stage.json"))
    assert digest(launch_path) == previous
    assert digest(manifest) == binding["candidate"]["cached_inputs_sha256"]
    launcher = shlex.split(launch_path.read_text())
    control = shlex.split((root / "control/launch.sh").read_text())
    assert launcher[-1] == control[-1] and launcher.count(LOCAL_FLAG) == 1 and FLAG not in launcher
    index = launcher.index(IMAGE)
    launcher[index:index] = ["-e", FLAG]
    changes = render(candidate)
    pins = {path: sha256(code.encode()).hexdigest() for path, code in changes.items()}
    transition = candidate / "graph-query-transition.json"
    details = json.loads(transition.read_bytes())
    assert details["candidate_backend_sha256"] == PINS[BACKEND]
    details["candidate_backend_sha256"] = pins[BACKEND]
    review_path = candidate / "launch-review.json"
    review = json.loads(review_path.read_bytes())
    assert review["formal_launch_sha256"] == previous

    for path, code in changes.items():
        (candidate / path).write_text(code)
    transition.write_text(json.dumps(details, indent=2) + "\n")
    launch_path.write_text(shlex.join(launcher) + "\n")
    review["formal_launch_sha256"] = digest(launch_path)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    entries = {key.strip(): value for value, key in
               (row.split(maxsplit=1) for row in manifest.read_text().splitlines())}
    for path in (*pins, transition.relative_to(candidate), Path("launch.sh"), Path("launch-review.json")):
        entries[path.as_posix()] = digest(candidate / path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    for script in ("launch.sh", "run_sglang_a3_tail_formal.sh"):
        subprocess.run(["bash", "-n", script], cwd=candidate, check=True)
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    proof = {
        "feature_flag": FLAG, "original_rebound_launch_sha256": previous,
        "candidate_launch_sha256": review["formal_launch_sha256"],
        "candidate_inputs_sha256": digest(manifest),
        "engine_arguments_unchanged": True,
        "altered_sources": {path.as_posix(): value for path, value in pins.items()},
    }
    (candidate / "compact-stage.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh_peer_root", type=Path)
    print(json.dumps(stage(parser.parse_args().fresh_peer_root.resolve(strict=True)), indent=2))
