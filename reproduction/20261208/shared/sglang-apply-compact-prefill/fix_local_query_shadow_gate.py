"""Gate local query layout only while G48 is executing its reference comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from stage_compact_prefill import BACKEND, PINS, once


DORMANT = "(self._g48_shadow is not None and not self._g48_shadow.disabled)"
ACTIVE = "(self._g48_shadow is not None and self._g48_shadow.active is not None)"
RECIPES = ("resident", "compact")


def render(source, recipe):
    if recipe == "resident":
        assert sha256(source.encode()).hexdigest() == PINS[BACKEND]
    else:
        assert sha256(source.encode()).hexdigest() == "c120bce83380143052d5f4208c090041b588927219b6366cbfafe1d599a1f50f"
    source = once(source, f"or {DORMANT}\n                    or (self._qli_shadow",
                  f"or {ACTIVE}\n                    or (self._qli_shadow")
    if recipe == "compact":
        source = once(source, f"or {DORMANT}):\n                raise RuntimeError('Compact WO_A",
                      f"or {ACTIVE}):\n                raise RuntimeError('Compact WO_A")
    # compare() short circuits when there is no active window. Keeping that
    # condition at its call site prevents a compact tensor reaching the shadow.
    source = once(source, "elif self._g48_shadow is not None and not self._g48_shadow.disabled:",
                  "elif self._g48_shadow is not None and self._g48_shadow.active is not None:")
    compile(source, BACKEND.as_posix(), "exec")
    return source


def stage(candidate, recipe, launch_proof):
    assert not any((candidate / name).exists() for name in ("formal.phase", "formal.exit", "shadow-gate-proof.json"))
    backend = candidate / BACKEND
    from_bytes = backend.read_bytes()
    source = render(from_bytes.decode(), recipe)
    marked = candidate / "graph-query-transition.json"
    transition = json.loads(marked.read_bytes())
    prior = sha256(from_bytes).hexdigest()
    assert transition["candidate_backend_sha256"] == prior
    proof = json.loads(launch_proof.read_bytes())
    assert proof["altered_sources"][BACKEND.as_posix()] == prior
    assert proof["candidate_launch_sha256"] == sha256((candidate / "launch.sh").read_bytes()).hexdigest()
    new = sha256(source.encode()).hexdigest()
    transition["candidate_backend_sha256"] = new
    proof["altered_sources"][BACKEND.as_posix()] = new
    manifest = candidate / "inputs.sha256"
    items = {key.strip(): value for value, key in
             (row.split(maxsplit=1) for row in manifest.read_text().splitlines())}
    assert items[BACKEND.as_posix()] == prior
    backend.write_text(source)
    marked.write_text(json.dumps(transition, indent=2) + "\n")
    items[BACKEND.as_posix()] = new
    items[marked.name] = sha256(marked.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{items[key]}  {key}\n" for key in sorted(items)))
    proof["candidate_inputs_sha256"] = sha256(manifest.read_bytes()).hexdigest()
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    launch_proof.write_text(json.dumps(proof, indent=2) + "\n")
    outcome = {"recipe": recipe, "old_backend_sha256": prior, "new_backend_sha256": new,
               "launch_sha256": proof["candidate_launch_sha256"], "active_shadow_behavior_preserved": True}
    (candidate / "shadow-gate-proof.json").write_text(json.dumps(outcome, indent=2) + "\n")
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("launch_proof", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
