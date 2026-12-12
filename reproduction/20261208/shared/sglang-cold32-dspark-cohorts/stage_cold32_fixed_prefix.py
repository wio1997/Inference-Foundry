"""Reuse the cold 32K lease, serving, and fixed-answer runner for a prefix probe."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from stage_cold32_cohorts import stage as clone
from stage_fuseep_batch_validation_formal import digest, read_manifest


WORKER_PATH = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py"
WORKER_SHA = "2e4c80195e0a779610711db005255c0732b8e166d77b85185a04d07138f6db71"
RUNNER_SHA = "0fbcb61950090abaacc050733131ee96489e0812e89ffccb96bc37b9d5d45db3"
PROPOSAL = "SGLANG_DSPARK_FOLDED_PROPOSAL"


def trace_worker(source):
    assert sha256(source).hexdigest() == WORKER_SHA
    code = source.decode()
    anchor = "        self._observers.observe_verify_step(\n"
    assert code.count(anchor) == 1
    trace = '''        parallel = get_parallel()
        if parallel.attn_tp_rank == 0:
            probe_rids = [req.rid for req in batch.reqs
                          if isinstance(req.rid, str) and req.rid.startswith("fixed-c32-fixed-")]
            if probe_rids:
                logger.info("TASK18_FIXED_PREFIX_FOLD dp=%d step=%d folded=%d target_folded=%d target_graph=%d rids=%s",
                            parallel.attn_dp_rank, batch.forward_iter, proposal.folded,
                            folded_accept, can_run_cuda_graph, ",".join(probe_rids))
'''
    code = code.replace(anchor, trace + anchor)
    compile(code, WORKER_PATH, "exec")
    return code


def stage(control, candidate, worker_source, private_probe_file, arm):
    proof = clone(control, candidate)
    worker = candidate / "overlay/task18_cold32_fixed_prefix_worker.py"
    worker.write_text(trace_worker(worker_source.read_bytes()))
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    entry = args.index("--entrypoint")
    assert not any(PROPOSAL in arg or WORKER_PATH in arg for arg in args)
    args[entry:entry] = ["-e", f"{PROPOSAL}={int(arm == 'folded')}", "-v", f"{worker.resolve()}:{WORKER_PATH}:ro"]
    launch.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    meta = json.loads(review.read_bytes())
    meta["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(meta, indent=2) + "\n")

    runner = candidate / "run_sglang_a3_tail_formal.sh"
    assert digest(runner) == RUNNER_SHA
    raw = runner.read_text()
    anchor = '''printf 'cold-%s-aisbench\\n' "${profiles[*]}" >formal.phase'''
    start = raw.index(anchor)
    end = raw.index('for profile in "${profiles[@]}"; do', start)
    private_path = shlex.quote(str(private_probe_file.resolve(strict=True)))
    probe_body = (
        "printf 'cold32-fixed-prefix\\n' >formal.phase\n"
        f'timeout --kill-after=20 1200 python3 -B probe_cold32_fixed_prefix.py {private_path} "$log" >probe.json.next\n'
        'mv -- probe.json.next probe.json\n'
    )
    runner.write_text(raw[:start] + probe_body + raw[end:])
    probe = candidate / "probe_cold32_fixed_prefix.py"
    copyfile(Path(__file__).with_name(probe.name), probe)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (launch, runner, review, worker, probe):
        entries[file.relative_to(candidate).as_posix()] = digest(file)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    subprocess.run(["bash", "-n", str(runner)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "launch_sha256": digest(launch), "worker_sha256": digest(worker), "proposal_arm": arm}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "worker_source", "private_probe_file"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=("folded", "eager"))
    args = parser.parse_args()
    print(json.dumps(stage(**vars(args)), indent=2))
