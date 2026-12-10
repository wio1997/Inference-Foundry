"""Use the exact one-row lookup with the second host-table replica."""

import argparse
import json
from pathlib import Path
import subprocess

import stage_fuseep_batch_validation_formal as common


BASE = "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf"
INIT = '''            if self.host_table is None or not self._shared:
                raise ValueError("NPU Engram candidate requires cpu/per_node placement")
'''
LOADER = '''        def _load_rows(self, param, loaded_weight):
'''
LOOKUP = '''            return gather(*self._npu_ptrs, indices, self.dim, total_rows=self._npu_total_rows)
'''


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected Engram source anchor: {old.strip()}")
    return text.replace(old, new, 1)


def render(text):
    text = edit(text, INIT, INIT + "            self._host_replica = None\n")
    text = edit(text, LOADER, '''        def finish_load(self, label):
            from engram_host_replica import create_or_refresh_replica

            super().finish_load(label)
            device = torch.device("npu", torch.npu.current_device())
            self._host_replica = create_or_refresh_replica(
                self.host_table, self._host_replica, self._npu_total_rows, self.dim, device, label
            )

''' + LOADER)
    return edit(text, LOOKUP, '''            pointers = self._npu_ptrs
            if self._host_replica is not None and indices.numel() >= 8192:
                pointers = self._host_replica.pointers
            return gather(*pointers, indices, self.dim, total_rows=self._npu_total_rows)
''')


def stage(control, output, module):
    root = Path("runtime/compat/runtime/g33")
    uva = root / "engram_npu_uva.py"
    added = root / module.name
    if common.digest(control / uva) != BASE:
        raise ValueError("The qualified G33 adapter changed")
    common.bind = lambda wrapper, model: (wrapper, model)
    common.stage(control, output)
    candidate = output / uva
    sibling = output / added
    if candidate.resolve(strict=True) != candidate or sibling.exists():
        raise ValueError("Engram adapter mount must be private")
    text = render(candidate.read_text())
    compile(text, uva.name, "exec")
    candidate.write_text(text)
    sibling.write_bytes(module.read_bytes())
    manifest = output / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for path in (uva, added):
        entries[path.as_posix()] = common.digest(output / path)
    manifest.write_text("".join(f"{entries[p]}  {p}\n" for p in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=output, check=True)
    launch = json.loads((output / "batch-validation-launch.json").read_bytes())
    if any(r["base"] != r["candidate"] for r in launch["changed_mounted_sources"]):
        raise ValueError("Unexpected model or MoE change")
    launch["changed_mounted_sources"] = [
        {"path": uva.as_posix(), "base": BASE, "candidate": common.digest(candidate)},
        {"path": added.as_posix(), "candidate": common.digest(sibling)},
    ]
    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("module", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.output.resolve(strict=True), args.module), indent=2))
