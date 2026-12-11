"""Use 4096-token local prefill chunks when the scheduler has active decode work."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_fuseep_batch_validation_formal import read_manifest
from stage_graph_query_readback import stage as clone_formal


SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
SCHEDULER_DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"


def bind_scheduler(source):
    if sha256(source).hexdigest() != SCHEDULER_SHA:
        raise ValueError("Unexpected selected scheduler source")
    text = source.decode()
    node, = (item for item in ast.walk(ast.parse(text))
             if isinstance(item, ast.FunctionDef) and item.name == "_get_new_batch_prefill_raw")
    lines = text.splitlines(keepends=True)
    begin, end = node.lineno - 1, node.end_lineno
    body = "".join(lines[begin:end])
    anchor = "        # Prefill policy\n"
    assert body.count(anchor) == 1
    addition = """        if (
            chunked_prefill_size == 8192
            and running_bs > 0
            and not running_batch.is_prefill_only
            and not self.is_mixed_chunk
        ):
            chunked_prefill_size = 4096

"""
    result = "".join(lines[:begin]) + body.replace(anchor, addition + anchor) + "".join(lines[end:])
    compile(result, SCHEDULER_DESTINATION, "exec")
    return result


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash):
    proof = clone_formal(control, candidate, accepted_hash, launch_hash, inputs_hash,
                         build_backend=None, run_label="mixed-prefill-4096")
    args = shlex.split((candidate / "launch.sh").read_text())
    scheduler, = {Path(arg.split(":", 1)[0]) for i, arg in enumerate(args)
                   if i and args[i-1] == "-v" and arg.endswith(f":{SCHEDULER_DESTINATION}:ro")}
    scheduler.resolve(strict=True).relative_to(candidate.resolve())
    assert not scheduler.is_symlink()
    scheduler.write_text(bind_scheduler(scheduler.read_bytes()))
    path = scheduler.relative_to(candidate).as_posix()
    digest = sha256(scheduler.read_bytes()).hexdigest()
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    entries[path] = digest
    manifest.write_text("".join(f"{entries[file]}  {file}\n" for file in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "scheduler_sha256":digest, "scheduler_relative_path":path,
            "mixed_prefill_chunk_size":4096, "prefill_only_chunk_size":8192}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("accepted_hash")
    parser.add_argument("launch_hash")
    parser.add_argument("inputs_hash")
    args = parser.parse_args()
    print(json.dumps(stage(args.control,args.candidate,args.accepted_hash,args.launch_hash,args.inputs_hash),indent=2))
