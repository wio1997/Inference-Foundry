"""Bind a qualified SPS table and the TP4 tier candidate to the pinned control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_tp4_adaptive_tier import OPTION, render
from prepare_ascend_ragged_window import NATIVE_PATH as WINDOW_MOUNT, render as render_window
from prepare_ascend_ragged_metadata import METADATA_MOUNT, NATIVE_SHA as METADATA_NATIVE_SHA, render as render_metadata
from prepare_tp4_packed_graph import GRAPH_MOUNT, GRAPH_OPTION, check as check_graph, render as render_graph


PLANNER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_planner.py"
WORKER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py"
WORKER_SHA = "2e4c80195e0a779610711db005255c0732b8e166d77b85185a04d07138f6db71"
TABLE_MOUNT = "/task/sps-calibration/dspark-sps.json"
TABLE_ARG = "--speculative-dspark-sps-table-path"
KV_OPTION = "--max-total-tokens"
REFERENCE_KV_CAPACITY = 1100000
HEADROOM_KV_CAPACITIES = (800000, 950016)


def set_kv_capacity(args, requested):
    assert requested in HEADROOM_KV_CAPACITIES
    expected = f" {KV_OPTION} {REFERENCE_KV_CAPACITY} "
    assert args[-1].count(KV_OPTION) == 1 and args[-1].count(expected) == 1
    args[-1] = args[-1].replace(expected, f" {KV_OPTION} {requested} ", 1)


def apply_control_kv_capacity(stage_dir, requested):
    if requested is None:
        return
    from stage_fuseep_batch_validation_formal import read_manifest

    launch = stage_dir / "launch.sh"
    args = shlex.split(launch.read_text())
    set_kv_capacity(args, requested)
    launch.write_text(shlex.join(args) + "\n")
    review = stage_dir / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = sha256(launch.read_bytes()).hexdigest()
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = stage_dir / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (launch, review):
        entries[file.name] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {name}\n" for name, value in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=stage_dir, check=True)


def qualified_table(calibration):
    if (calibration / "calibration.exit").read_text().strip() != "0":
        raise ValueError("SPS calibration did not qualify")
    audit_path = calibration / "sps-calibration-audit.json"
    audit = json.loads(audit_path.read_bytes())
    if not audit["full_steady_step_coverage"] or audit["profile_context_tokens"] != 65536:
        raise ValueError("SPS table does not cover the requested 64K graph sizes")
    stage = Path((calibration / "candidate.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(calibration.resolve(strict=True))
    table = stage / "runtime/sps-calibration/dspark-sps.json"
    table_sha = sha256(table.read_bytes()).hexdigest()
    if audit["source_sha256"][table.name] != table_sha:
        raise ValueError("SPS table no longer matches the verified calibration")
    return table, table_sha, sha256(audit_path.read_bytes()).hexdigest()


def launch_arguments(args, planner):
    entry = args.index("--entrypoint")
    options = ("SGLANG_RAGGED_VERIFY_MODE", OPTION)
    existing = {arg.split("=", 1)[0] for arg in args[:entry] if "=" in arg}
    if existing.intersection(options) or TABLE_ARG in args[-1]:
        raise ValueError("The base launch already configures adaptive verification")
    if any(arg.endswith(f":{PLANNER_MOUNT}:ro") for arg in args):
        raise ValueError("The base launch already replaces the DSpark planner")
    patched = args[:entry] + ["-e", f"{options[0]}=compact", "-e", f"{options[1]}=1",
                              "-v", f"{planner.resolve()}:{PLANNER_MOUNT}:ro"] + args[entry:]
    patched[-1] += f" {TABLE_ARG} {TABLE_MOUNT}"
    return patched


def trace_planner(code):
    anchor = "        batch.global_spec_verify_tier_num_tokens = gathered.tolist()\n"
    assert code.count(anchor) == 1
    trace = '''        if batch.forward_iter % 16 == 0:
            import time
            logger.info("TASK18_TP4_TIER_GATHER tp=%s step=%s bs=%s global_tiers=%s epoch_ns=%s",
                        get_parallel().tp_rank, batch.forward_iter, batch.batch_size(),
                        ",".join(map(str, batch.global_spec_verify_tier_num_tokens)), time.time_ns())
'''
    code = code.replace(anchor, anchor + trace, 1)
    compile(code, PLANNER_MOUNT, "exec")
    return code


def trace_worker(source):
    if sha256(source).hexdigest() != WORKER_SHA:
        raise ValueError("Unexpected native DSpark worker")
    code = source.decode()
    anchor = "        can_run_cuda_graph = target_verify.can_run_cuda_graph\n"
    assert code.count(anchor) == 1
    trace = '''        if batch.forward_iter % 16 == 0 and batch.global_spec_verify_tier_num_tokens is not None:
            import time
            graph_rows = layout.graph_num_tokens if run_compact and layout is not None else 0
            target_runner = self.target_worker.model_runner.decode_cuda_graph_runner
            native_rows = next((size * target_runner.captured_req_width for size in target_runner.capture_bs
                                if size >= (global_num_reqs or 0)), 0) if target_runner is not None else 0
            logger.info("TASK18_TP4_TIER_GRAPH tp=%s step=%s bs=%s global_bs=%s rows=%s replay=%d epoch_ns=%s native_rows=%s",
                        get_parallel().tp_rank, batch.forward_iter, bs, global_num_reqs or 0,
                        graph_rows, can_run_cuda_graph, time.time_ns(), native_rows)
'''
    code = code.replace(anchor, anchor + trace, 1)
    compile(code, WORKER_MOUNT, "exec")
    return code


def stage(control, candidate, planner_source, calibration, trace_worker_source=None, window_source=None, window_proof=None,
          metadata_proof=None, graph_source=None, graph_proof=None, kv_capacity=None):
    from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_control

    table, table_sha, audit_sha = qualified_table(calibration)
    planner_code = render(planner_source.read_bytes())
    if trace_worker_source is not None:
        planner_code = trace_planner(planner_code)
    if (window_source is None) != (window_proof is None):
        raise ValueError("Ragged window source and its device proof must travel together")
    if (graph_source is None) != (graph_proof is None):
        raise ValueError("Packed graph source and CPU proof must travel together")
    window_code, window_sha = None, None
    if window_source is not None:
        window_code = render_window(window_source.read_bytes())
        window_sha = sha256(window_code.encode()).hexdigest()
        chip = json.loads(window_proof.read_bytes())
        assert chip["repaired_sha256"] == window_sha
        assert chip["original_result"] == "original_reproduced_i1_i8_buffer_mismatch"
        assert {case["graph_rows"] for case in chip["cases"] if case["exact_fields"] == 4} == {5, 10, 15, 20}
    proof = clone_control(control, candidate, ACCEPTED, LAUNCH, INPUTS,
                          build_backend=None, run_label="tp4-adaptive-verify")
    planner = candidate / "overlay/task18_tp4_dspark_planner.py"
    planner.write_text(planner_code)
    table_copy = candidate / "runtime/sps-calibration/dspark-sps.json"
    table_copy.parent.mkdir()
    copyfile(table, table_copy)
    launch = candidate / "launch.sh"
    args = launch_arguments(shlex.split(launch.read_text()), planner)
    if kv_capacity is not None:
        set_kv_capacity(args, kv_capacity)
    changed = [planner, table_copy, launch]
    graph_sha = None
    if graph_source is not None:
        source = graph_source.read_bytes()
        reviewed = check_graph(source)
        assert json.loads(graph_proof.read_bytes()) == reviewed
        suffix = f":{GRAPH_MOUNT}:ro"
        graph, = (Path(value[:-len(suffix)]) for option, value in zip(args, args[1:])
                  if option == "-v" and value.endswith(suffix))
        graph.resolve(strict=True).relative_to(candidate.resolve())
        assert not graph.is_symlink() and graph.read_bytes() == source
        graph.write_text(render_graph(source))
        graph_sha = reviewed["candidate_sha256"]
        assert not any(GRAPH_OPTION in arg for arg in args)
        entry = args.index("--entrypoint")
        args[entry:entry] = ["-e", f"{GRAPH_OPTION}=1"]
        changed.append(graph)
    metadata_sha = None
    if metadata_proof is not None:
        suffix = f":{METADATA_MOUNT}:ro"
        backend, = (Path(value[:-len(suffix)]) for option, value in zip(args, args[1:])
                    if option == "-v" and value.endswith(suffix))
        backend.resolve(strict=True).relative_to(candidate.resolve())
        assert not backend.is_symlink() and sha256(backend.read_bytes()).hexdigest() == METADATA_NATIVE_SHA
        code = render_metadata(backend.read_bytes())
        metadata_sha = sha256(code.encode()).hexdigest()
        cpu = json.loads(metadata_proof.read_bytes())
        assert cpu["candidate_sha256"] == metadata_sha and cpu["uses_existing_cpu_verify_lengths"]
        assert cpu["ragged_cases"] == 4 and cpu["uniform_preservation_cases"] == 1
        backend.write_text(code)
        changed.append(backend)
    if window_code is not None:
        window = candidate / "overlay/task18_ascend_ragged_window.py"
        window.write_text(window_code)
        entry = args.index("--entrypoint")
        args[entry:entry] = ["-v", f"{window.resolve()}:{WINDOW_MOUNT}:ro"]
        changed.append(window)
    if trace_worker_source is not None:
        worker = candidate / "overlay/task18_tp4_dspark_worker.py"
        worker.write_text(trace_worker(trace_worker_source.read_bytes()))
        entry = args.index("--entrypoint")
        args[entry:entry] = ["-v", f"{worker.resolve()}:{WORKER_MOUNT}:ro"]
        changed.append(worker)
    launch.write_text(shlex.join(args) + "\n")

    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = sha256(launch.read_bytes()).hexdigest()
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (*changed, review):
        entries[file.relative_to(candidate).as_posix()] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {name}\n" for name, value in sorted(entries.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": details["formal_launch_sha256"], "serving_arguments_unchanged": False,
            "planner_sha256": sha256(planner_code.encode()).hexdigest(), "sps_table_sha256": table_sha,
            "sps_audit_sha256": audit_sha, "mode": "compact", "simulated_acceptance": False,
            "graph_diagnostics": trace_worker_source is not None,
            "ascend_ragged_window_sha256": window_sha,
            "ascend_ragged_metadata_sha256": metadata_sha,
            "ascend_packed_graph_sha256": graph_sha,
            "requested_max_total_tokens": kv_capacity,
            "launch_changes": ["compact mode", "TP4 tier agreement", "pinned SPS table"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "planner_source", "calibration"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trace-worker-source", type=Path)
    parser.add_argument("--window-source", type=Path)
    parser.add_argument("--window-proof", type=Path)
    parser.add_argument("--metadata-proof", type=Path)
    parser.add_argument("--graph-source", type=Path)
    parser.add_argument("--graph-proof", type=Path)
    parser.add_argument("--kv-capacity", type=int, choices=HEADROOM_KV_CAPACITIES)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
