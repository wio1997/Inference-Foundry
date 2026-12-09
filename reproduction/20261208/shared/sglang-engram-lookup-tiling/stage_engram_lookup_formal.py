"""Switch only the qualified large Engram lookup to four rows per program."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import stage_fuseep_batch_validation_formal as common


UVA_SHA = "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf"
KERNEL_SHA = "6516f6599761dfcf718042ceaeade2385b42de901e3bb39581abaa921937deef"
GATHER_SITE = '''    if ids.numel():
        _gather_int8_e8m0[(ids.numel(),)](weight_ptrs, scale_ptrs, ids, output, total_rows,
                                        WIDTH=dim, GROUP=32, CHUNK=CHUNK_ROWS,
                                        num_warps=4)
'''
TILED_GATHER = '''    count = ids.numel()
    if count >= 8192 and dim == 256:
        from engram_lookup_rowloop import gather_rowloop
        gather_rowloop[((count + 3) // 4,)](
            weight_ptrs, scale_ptrs, ids, output, total_rows, count,
            dim, 32, CHUNK_ROWS, 4, num_warps=4,
        )
        global _ROWLOOP_REPORTED
        if not _ROWLOOP_REPORTED:
            from logging import getLogger
            getLogger(__name__).info("TASK18 Engram UVA rowloop uses four rows, first count=%d", count)
            _ROWLOOP_REPORTED = True
    elif count:
        _gather_int8_e8m0[(count,)](weight_ptrs, scale_ptrs, ids, output, total_rows,
                                   WIDTH=dim, GROUP=32, CHUNK=CHUNK_ROWS,
                                   num_warps=4)
'''


def render(text):
    anchor = "\n\ndef gather(weight_ptrs"
    if text.count(GATHER_SITE) != 1 or text.count(anchor) != 1:
        raise ValueError("Unexpected Engram gather adapter")
    return text.replace(GATHER_SITE, TILED_GATHER, 1).replace(anchor, "\n\n_ROWLOOP_REPORTED = False" + anchor, 1)


def stage(control, output, kernel):
    runtime = Path("runtime/compat/runtime/g33")
    file = runtime / "engram_npu_uva.py"
    target = runtime / "engram_lookup_rowloop.py"
    data = kernel.read_bytes()
    if hashlib.sha256(data).hexdigest() != KERNEL_SHA or common.digest(control / file) != UVA_SHA:
        raise ValueError("Device-tested kernel or qualified Engram source changed")
    common.bind = lambda wrapper, model: (wrapper, model)
    common.stage(control, output)
    module = output / file
    if module.resolve(strict=True) != module or (output / target).exists():
        raise ValueError("Engram stage paths must be private")
    rendered = render(module.read_text())
    compile(rendered, str(file), "exec")
    module.write_text(rendered)
    (output / target).write_bytes(data)
    manifest = output / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for path in (file, target):
        entries[path.as_posix()] = common.digest(output / path)
    manifest.write_text("".join(f"{entries[path]}  {path}\n" for path in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=output, check=True)
    launch_review = json.loads((output / "batch-validation-launch.json").read_bytes())
    if any(row["base"] != row["candidate"] for row in launch_review["changed_mounted_sources"]):
        raise ValueError("The vehicle unexpectedly changed the model or MoE implementation")
    launch_review["changed_mounted_sources"] = [
        {"path": file.as_posix(), "base": UVA_SHA, "candidate": common.digest(module)},
        {"path": target.as_posix(), "candidate": KERNEL_SHA},
    ]
    return launch_review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("kernel", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.output.resolve(strict=True), args.kernel), indent=2))
