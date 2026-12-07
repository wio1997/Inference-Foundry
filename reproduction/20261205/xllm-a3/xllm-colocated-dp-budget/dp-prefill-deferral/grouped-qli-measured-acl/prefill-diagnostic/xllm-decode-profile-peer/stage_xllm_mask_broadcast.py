"""Apply the measured mask expansion to a private copy of the xLLM runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ATTENTION = "214c772f682eb8c52657beed54cf30568e5ea3bb9421ef7b6474cab0f160a67e"
CAPSULE = "ac329a4107d19e92e95c42517aeb8bad89d451716f6c75157af479af97f3bbd3"
REPEAT = "return keep.repeat_interleave(block_size, dim=-1)[..., :width]"
BROADCAST = (
    "expanded = keep.unsqueeze(-1).expand(-1, -1, block_size)\n"
    "    return expanded.reshape(keep.shape[0], keep.shape[-1] * block_size)[..., :width]"
)


def stage(reference, candidate):
    if reference == candidate:
        raise ValueError("Stage the change in a separate runtime directory")
    manifest = (reference / "runtime.sha256").read_bytes()
    if sha256(manifest).hexdigest() != CAPSULE:
        raise ValueError("The runtime manifest differs from the captured reference")
    subprocess.run(["sha256sum", "--check", "--quiet", "runtime.sha256"], cwd=reference, check=True)
    original = (reference / "csa2_attention.py").read_bytes()
    if sha256(original).hexdigest() != ATTENTION:
        raise ValueError("The mounted attention source differs from the captured reference")
    source = original.decode()
    if source.count(REPEAT) != 2:
        raise ValueError("Expected both candidate-mask expansion sites")
    updated = source.replace(REPEAT, BROADCAST)
    compile(updated, "csa2_attention.py", "exec")
    attention = candidate / "csa2_attention.py"
    digest = sha256(updated.encode()).hexdigest()
    replacement = manifest.decode().replace(f"{ATTENTION}  csa2_attention.py", f"{digest}  csa2_attention.py")
    if replacement == manifest.decode():
        raise ValueError("The attention source is missing from the original manifest")
    for path, contents in ((attention, updated), (candidate / "runtime.sha256", replacement)):
        pending = path.with_suffix(path.suffix + ".next")
        with pending.open("x") as stream:
            stream.write(contents)
        pending.replace(path)
    subprocess.run(["sha256sum", "--check", "--quiet", "runtime.sha256"], cwd=candidate, check=True)
    return {"original_attention_sha256": ATTENTION, "candidate_attention_sha256": digest,
            "candidate_runtime_manifest_sha256": sha256(replacement.encode()).hexdigest(),
            "changed_expansion_sites": 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.reference.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
