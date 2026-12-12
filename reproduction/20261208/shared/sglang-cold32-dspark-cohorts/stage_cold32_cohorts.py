"""Replay the qualified cold 32K recipe with native DSpark request diagnostics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess


PINS = {
    "launch.sh": "48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6",
    "inputs.sha256": "13db06bad00ebed6516f4cf8f2e5a11336bcccfd0f06eb1bd139985ca7a6c95c",
    "fixed-answer-32768.json": "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5",
    "run_sglang_a3_tail_formal.sh": "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92",
}
ACCEPTED = "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c"
SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
SCHEDULER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"


def render_scheduler(raw):
    assert sha256(raw).hexdigest() == SCHEDULER_SHA
    text = raw.decode()
    begin = text.index("    def handle_generate_request(\n")
    end = text.index("    def _handle_generate_request(\n", begin)
    block = text[begin:end]
    anchor = "        with ExitStack() as mm_cleanup:\n"
    assert block.count(anchor) == 1
    trace = '''        if (
            get_parallel().attn_tp_rank == 0 and isinstance(recv_req.input_text, str)
            and recv_req.input_ids is not None and len(recv_req.input_ids) >= 32768
        ):
            from hashlib import sha256
            import json

            input_tag = sha256(json.dumps(recv_req.input_text, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            rid_tag = sha256(str(recv_req.rid).encode()).hexdigest()
            logger.info("TASK18_C32_DSPARK_RID rid_sha=%s input_sha=%s epoch_ns=%s",
                        rid_tag, input_tag, time.time_ns())
'''
    text = text[:begin] + block.replace(anchor, trace + anchor, 1) + text[end:]
    compile(text, SCHEDULER_MOUNT, "exec")
    return text


def stage(control, candidate):
    from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest

    assert not any(candidate.iterdir()) and (control / "formal.exit").read_text().strip() == "0"
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == ACCEPTED and all(digest(control / key) == value for key, value in PINS.items())
    args = shlex.split((control / "launch.sh").read_text())
    key = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(arg[len(key):]).relative_to("/task") for arg in args if arg.startswith(key))
    output = Path(json.loads((control / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs, seeds = immutable_inputs(control, candidate, args, output)
    if "SGLANG_TASK18_DP_SYNC_SHM=/task/dp-sync-shm" in args:
        from dp_sync_shm import SharedExchange

        shared = candidate / "runtime/dp-sync-shm"
        library = shared / "libdp_sync_shm.so"
        assert digest(library) == "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
        state = shared / "exchange.bin"
        assert state.relative_to(candidate).as_posix() not in read_manifest(candidate / "inputs.sha256")
        state.unlink(missing_ok=True)
        exchange = SharedExchange(library, state, 16, 13, create=True)
        exchange.close()

    for i, term in enumerate(args[1:], 1):
        if args[i - 1] != "-v":
            continue
        host, dest, *mode = term.split(":")
        original = Path(host)
        if original.is_relative_to(control):
            path = candidate / original.relative_to(control)
            if original.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            path.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(path), dest, *mode))
    target = f":{SCHEDULER_MOUNT}:ro"
    scheduler, = (Path(term[:-len(target)]) for option, term in zip(args, args[1:])
                  if option == "-v" and term.endswith(target))
    scheduler.resolve(strict=True).relative_to(candidate.resolve())
    assert not scheduler.is_symlink()
    scheduler.write_text(render_scheduler(scheduler.read_bytes()))

    name = "task18-sglang-cold32-dspark-cohorts-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[label] = "task18.run=" + name
    entry = args.index("--entrypoint")
    assert not any(arg.startswith("SGLANG_DSPARK_DEBUG_DUMP=") for arg in args[:entry])
    args[entry:entry] = ["-e", "SGLANG_DSPARK_DEBUG_DUMP=core,reqs,step_cpu_time"]
    launch = candidate / "launch.sh"
    launch.write_text(shlex.join(args) + "\n")
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    review = candidate / "launch-review.json"
    meta = json.loads(review.read_bytes())
    meta["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(meta, indent=2) + "\n")
    runner = candidate / "run_sglang_a3_tail_formal.sh"
    base = runner.read_text()
    marker = 'for profile in "${profiles[@]}"; do\n    printf \'%sk-fixed-answers\\n\''
    assert base.count(marker) == 1
    runner.write_text(base.replace(marker, 'python3 -B capture_cold32_dspark_state.py >dspark-state.json\n' + marker))
    capture = candidate / "capture_cold32_dspark_state.py"
    copyfile(Path(__file__).with_name(capture.name), capture)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (launch, name_file, review, runner, scheduler, capture):
        entries[file.relative_to(candidate).as_posix()] = digest(file)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-n", str(runner)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {"reference_accepted_sha256": ACCEPTED, "launch_sha256": digest(launch), "scheduler_sha256": digest(scheduler),
            "runtime_args_unchanged": True, "frozen_inputs": inputs, "compile_seeds": seeds, "formal_scoring_eligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
