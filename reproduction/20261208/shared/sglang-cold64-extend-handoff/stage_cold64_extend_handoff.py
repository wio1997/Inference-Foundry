"""Observe one host rank per DP at the Decode-to-global-Extend handoff."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess


SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
SCHEDULER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"

PROBE_SETUP = '''        trace_parallel = get_parallel()
        trace_peer = (
            trace_parallel.pp_rank == 0
            and trace_parallel.attn_tp_rank == 0
            and trace_parallel.attn_cp_rank == 0
        )

        def copy_ready(event):
            query = getattr(event, "query", None)
            return int(query()) if callable(query) else -1

'''

OBSERVE = '''            handoff = None
            if (
                trace_peer and batch is not None and batch.is_extend_in_batch
                and not process_last_batch_early and self.result_queue
            ):
                prior, result = self.result_queue[0]
                if not prior.is_extend_in_batch:
                    event = getattr(result, "copy_done", None)
                    handoff = (prior.forward_iter, prior.forward_mode.name, event,
                               time.monotonic_ns(), copy_ready(event))

'''

PUBLISH = '''                    if handoff is None:
                        pop_and_process()
                    else:
                        prior_step, prior_mode, event, chosen_ns, ready_before = handoff
                        worker_return_ns = time.monotonic_ns()
                        ready_after = copy_ready(event)
                        retire_start_ns = time.monotonic_ns()
                        pop_and_process()
                        retire_end_ns = time.monotonic_ns()
                        logger.info(
                            "TASK18_EXTEND_HANDOFF tp=%d dp=%d prior=%d prior_mode=%s step=%d mode=%s "
                            "tokens=%d requests=%d plan_ns=%d chosen_ns=%d worker_return_ns=%d "
                            "retire_start_ns=%d retire_end_ns=%d wall_ns=%d before=%d after=%d",
                            trace_parallel.tp_rank, trace_parallel.dp_rank,
                            prior_step, prior_mode, batch.forward_iter, batch.forward_mode.name,
                            batch.extend_num_tokens or 0, batch.batch_size(),
                            probe_plan_ns, chosen_ns, worker_return_ns, retire_start_ns,
                            retire_end_ns, time.time_ns(), ready_before, ready_after,
                        )
'''


def render(source):
    if sha256(source).hexdigest() != SCHEDULER_SHA:
        raise ValueError("Unexpected scheduler source")
    text = source.decode()
    method, = (node for node in ast.walk(ast.parse(text))
               if isinstance(node, ast.FunctionDef) and node.name == "event_loop_overlap")
    lines = text.splitlines(keepends=True)
    begin, end = method.lineno - 1, method.end_lineno
    block = "".join(lines[begin:end])
    changes = {
        "        def pop_and_process():\n": PROBE_SETUP + "        def pop_and_process():\n",
        "            # Get the next batch to run\n": (
            "            probe_plan_ns = time.monotonic_ns() if trace_peer else 0\n"
            "            # Get the next batch to run\n"
        ),
        "            # Launch the current batch\n": OBSERVE + "            # Launch the current batch\n",
        "                if not process_last_batch_early:\n                    pop_and_process()\n": (
            "                if not process_last_batch_early:\n" + PUBLISH
        ),
    }
    for anchor, replacement in changes.items():
        assert block.count(anchor) == 1
        block = block.replace(anchor, replacement, 1)
    result = "".join(lines[:begin]) + block + "".join(lines[end:])
    compile(result, SCHEDULER_MOUNT, "exec")
    return result


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash):
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_formal

    proof = clone_formal(
        control, candidate, accepted_hash, launch_hash, inputs_hash,
        build_backend=None, run_label="extend-handoff",
    )
    args = shlex.split((candidate / "launch.sh").read_text())
    scheduler, = {Path(arg.split(":", 1)[0]) for i, arg in enumerate(args)
                  if i and args[i - 1] == "-v" and arg.endswith(f":{SCHEDULER_MOUNT}:ro")}
    key = scheduler.resolve(strict=True).relative_to(candidate.resolve()).as_posix()
    assert not scheduler.is_symlink()
    scheduler.write_text(render(scheduler.read_bytes()))
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    entries[key] = sha256(scheduler.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{entries[p]}  {p}\n" for p in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "scheduler_relative_path": key, "scheduler_sha256": entries[key],
            "formal_scoring_eligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    for key in ("accepted_hash", "launch_hash", "inputs_hash"):
        parser.add_argument(key)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
