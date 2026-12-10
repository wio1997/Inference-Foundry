"""Replace the admitted cold-64K CPU scheduler exchange in an isolated run."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from dp_sync_shm import SharedExchange
from prepare_cold64_tail_tokenizer import FLAG, stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
SOURCE = "608047707bd0f8f73d7b3e46358aa77520da201e684eecc59f7a7b3891b44d54"
DP_SOURCE = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler_components/dp_attn.py"
DEVICE_ROOT = "/task/dp-sync-shm"
HOOK = '''_TASK18_DP_SYNC_SHM = os.environ.get("SGLANG_TASK18_DP_SYNC_SHM")
_task18_shared_exchange = None
_task18_shared_group = None
_task18_shared_rank = None
_task18_shared_calls = 0


def _exchange_scheduler_rows_local(global_flat, local_row, group, world_size):
    global _task18_shared_exchange, _task18_shared_group, _task18_shared_rank, _task18_shared_calls
    if (_TASK18_DP_SYNC_SHM is None or local_row.device.type != "cpu"
            or world_size != 16 or local_row.numel() != 13):
        return False
    if _task18_shared_exchange is None:
        from pathlib import Path

        from dp_sync_shm import SharedExchange

        members = torch.distributed.get_process_group_ranks(group)
        if members != list(range(16)) or torch.distributed.get_backend(group) != "gloo":
            raise ValueError("Shared scheduler exchange requires the fixed local Gloo group")
        root = Path(_TASK18_DP_SYNC_SHM)
        _task18_shared_exchange = SharedExchange(root / "libdp_sync_shm.so", root / "exchange.bin", 16, 13)
        _task18_shared_rank = torch.distributed.get_rank(group)
        _task18_shared_group = group
    elif _task18_shared_group is not group:
        raise RuntimeError("Scheduler CPU exchange group changed during a fixed-rank run")
    _task18_shared_exchange.exchange(_task18_shared_rank, local_row.data_ptr(), global_flat.data_ptr(), 120000)
    _task18_shared_calls += 1
    if _task18_shared_calls == 1 or _task18_shared_calls % 256 == 0:
        print(f"TASK18_DP_SYNC_SHM rank={_task18_shared_rank} calls={_task18_shared_calls} "
              f"wall_ns={time.time_ns()}", flush=True)
    return True


'''


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Expected one source anchor: {anchor!r}")
    return code.replace(anchor, replacement, 1)


def render(source):
    if digest(source) != SOURCE:
        raise ValueError("Scheduler adapter differs from the pinned image")
    original = source.read_text()
    anchor = "def exchange_sync_rows(\n"
    code = replace_once(original, anchor, HOOK + anchor)
    anchor = "    world_size = torch.distributed.get_world_size(group)\n    if local_row.device.type != \"cpu\" or world_size <= 2:\n"
    code = replace_once(code, anchor, '''    world_size = torch.distributed.get_world_size(group)
    if _exchange_scheduler_rows_local(global_flat, local_row, group, world_size):
        return
    if local_row.device.type != "cpu" or world_size <= 2:
''')
    if "\nimport os\n" not in code:
        code = replace_once(code, "\nimport time\n", "\nimport os\nimport time\n")
    compile(code, "dp_attn.py", "exec")
    return code


def prepare(control, candidate, source, library):
    binding = stage(control, candidate, 65536)
    args = shlex.split((candidate / "launch.sh").read_text())
    original = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{original[-1]} {FLAG}"
    args[-1] = original[-1]
    return bind_shared_exchange(control, candidate, source, library, args, binding, 65536)


def bind_shared_exchange(control, candidate, source, library, args, binding, profile):
    original = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == original[-1]
    root = candidate / "runtime/dp-sync-shm"
    root.mkdir()
    for path in (library, Path(__file__).with_name("dp_sync_shm.py")):
        copyfile(path, root / path.name)
    adapter = root / "dp_attn.py"
    adapter.write_text(render(source))
    state = SharedExchange(root / library.name, root / "exchange.bin", 16, 13, create=True)
    state.close()

    launcher = candidate / "launch.sh"
    assert "--disable-overlap-schedule" not in shlex.split(args[-1])
    assert f"{candidate / 'runtime'}:/task" in args or f"{candidate / 'runtime'}:/task:rw" in args
    assert not any(DP_SOURCE in arg for arg in args)
    path_at, = (i for i, item in enumerate(args) if item.startswith("PYTHONPATH="))
    args[path_at] = args[path_at].replace("PYTHONPATH=", f"PYTHONPATH={DEVICE_ROOT}:", 1)
    name = f"task18-sglang-cold{profile // 1024}-scheduler-shm-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = "task18.run=" + name
    at = args.index(IMAGE)
    args[at:at] = ["-e", f"SGLANG_TASK18_DP_SYNC_SHM={DEVICE_ROOT}", "-v", f"{adapter}:{DP_SOURCE}:ro"]
    launcher.write_text(shlex.join(args) + "\n")
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    review_file = candidate / "launch-review.json"
    review = json.loads(review_file.read_bytes())
    review["formal_launch_sha256"] = digest(launcher)
    review_file.write_text(json.dumps(review, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (launcher, name_file, review_file, adapter, root / library.name, root / "dp_sync_shm.py"):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {"reference_launch_sha256": binding["reference_launch_sha256"],
            "candidate_launch_sha256": digest(launcher), "selected_provider_sha256": SOURCE,
            "candidate_provider_sha256": digest(adapter), "shared_library_sha256": digest(root / library.name),
            "serving_arguments_unchanged": args[-1] == original[-1],
            "frozen_input_files": binding["frozen_input_files"], "compiled_seed_files": binding["compile_seed_files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "candidate", "source", "library"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(*(arg.resolve(strict=True) for arg in vars(args).values())), indent=2))
