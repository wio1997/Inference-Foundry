"""Apply the validated CANN receiver reduction rewrite to a pending wide arm."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile


SOURCE = "swa-tail-overlay/fuseep_dsv41.py"
BEFORE = "b467c6c81820f8812de0c585fcef155cd0c9ed73eeb70d6bdd36260d966047fb"
AFTER = "8ef957f95c54dcc854126ecac677241b2f6465b43f30722cc8c17bf93d57105e"
OLD = """    full = (counts[0, :-1] + counts[1, :-1]).max()
    waves = counts[:, :-1].max(dim=1).values
    received = torch.stack((full, waves[0], waves[1], counts[:, -1].sum())).tolist()
"""
NEW = """    first, second = counts.cpu().tolist()
    total = max(a + b for a, b in zip(first[:-1], second[:-1]))
    received = (total, max(first[:-1]), max(second[:-1]), first[-1] + second[-1])
"""


def patched(raw):
    assert sha256(raw).hexdigest() == BEFORE
    source = raw.decode()
    assert source.count(OLD) == 1
    new = source.replace(OLD, NEW, 1)
    assert sha256(new.encode()).hexdigest() == AFTER
    compile(new, SOURCE, "exec")
    return new.encode()


def replace(path, data):
    mode = path.stat().st_mode & 0o777
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".wide48-", delete=False) as change:
        change.write(data)
        name = change.name
    os.chmod(name, mode)
    os.replace(name, path)


def json_bytes(data):
    return (json.dumps(data, indent=2) + "\n").encode()


def stage(root):
    binding_path = root / "fresh-wide48-pair.json"
    binding = json.loads(binding_path.read_bytes())
    wide = (root / binding["wide_stage"]).resolve(strict=True)
    wide.relative_to(root)
    with (wide / "formal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (root / "pair.phase").read_text().strip() == "narrow"
        assert not any((wide / name).exists() for name in ("formal.phase", "formal.exit"))
        source = wide / SOURCE
        updated = patched(source.read_bytes())
        proof_path, manifest = (wide / name for name in ("wide48-proof.json", "inputs.sha256"))
        proof = json.loads(proof_path.read_bytes())
        rows = {name.strip():digest for digest,name in
                (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
        assert rows[SOURCE] == binding["wide_sources"][SOURCE] == proof["rendered_sources"][SOURCE] == BEFORE
        assert sha256((wide / "launch.sh").read_bytes()).hexdigest() == proof["formal_launch_sha256"]
        rows[SOURCE] = binding["wide_sources"][SOURCE] = proof["rendered_sources"][SOURCE] = AFTER
        pins = "".join(f"{rows[name]}  {name}\n" for name in sorted(rows)).encode()
        proof["input_manifest_sha256"] = sha256(pins).hexdigest()
        replace(source, updated)
        replace(binding_path, json_bytes(binding))
        replace(proof_path, json_bytes(proof))
        replace(manifest, pins)
        return {"previous_expert_sha256":BEFORE,"expert_sha256":AFTER,
                "launch_sha256":proof["formal_launch_sha256"],"input_manifest_sha256":proof["input_manifest_sha256"],
                "narrow_arm_untouched":True,"wide_arm_bound_before_start":True}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(stage(parser.parse_args().root.resolve(strict=True)),indent=2))
