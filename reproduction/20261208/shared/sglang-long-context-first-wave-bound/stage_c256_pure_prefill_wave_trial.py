"""Stage the pure-prefill dispatch on a frozen long-context serving recipe."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from prepare_c256_pure_prefill_wave_sources import PINS, patch_dp, patch_scheduler, patch_wrapper
from stage_c256_prefill_two_waves import WRAPPER, stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


SCHEDULER = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"
DP_ATTENTION = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler_components/dp_attn.py"


def selected_mount(args, target):
    suffix = f":{target}:ro"
    path, = (Path(x[:-len(suffix)]) for x in args if x.endswith(suffix))
    return path


def rewrite(path, name, render, expected):
    assert not path.is_symlink() and digest(path) == expected
    code = render(path.read_text())
    compile(code, name, "exec")
    path.write_text(code)


def prepare(reference, candidate, dp_source):
    inherited = stage(reference, candidate, "two-wave")
    input_tokens = inherited.get("input_tokens", 262144)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    assert not any("SGLANG_TASK18_DP_SYNC_SHM" in arg or DP_ATTENTION in arg for arg in args)
    wrapper = selected_mount(args, WRAPPER)
    scheduler = selected_mount(args, SCHEDULER)
    for path in (wrapper, scheduler):
        path.resolve(strict=True).relative_to(candidate)
    expected_wrapper = PINS["fuseep_dsv41.py"]
    renderer = patch_wrapper
    if input_tokens == 131072:
        expected_wrapper = "3f24fc0c1431d47610666d80d000e11fe3a467053b0bc9dc15dc5d7a3a7bc4a4"

        def renderer(source):
            code = patch_wrapper(source)
            assert code.count("_two_wave_steps % 16") == 1
            return code.replace("_two_wave_steps % 16", "_two_wave_steps % 4", 1)

    rewrite(wrapper, "fuseep_dsv41.py", renderer, expected_wrapper)
    rewrite(scheduler, "scheduler.py", patch_scheduler, PINS["scheduler.py"])
    assert digest(dp_source) == PINS["dp_attn.py"]
    code = patch_dp(dp_source.read_text())
    compile(code, DP_ATTENTION, "exec")
    dp = candidate / "external-inputs/task18_pure_prefill_dp_attn.py"
    assert not dp.exists()
    dp.parent.mkdir(exist_ok=True)
    dp.write_text(code)
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-v", f"{dp.resolve()}:{DP_ATTENTION}:ro"]
    name = f"task18-cold{input_tokens // 1024}-pure-two-wave-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    stage_name = candidate / "name"
    stage_name.write_text(name + "\n")
    assert args[-1] == shlex.split((reference / "launch.sh").read_text())[-1]
    launch.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    notes = json.loads(review.read_bytes())
    notes["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(notes, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    rows = read_manifest(manifest)
    for path in (wrapper, scheduler, dp, stage_name, launch, review):
        rows[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(rows.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**inherited, "mode": "pure-two-wave", "wrapper_sha256": digest(wrapper),
            "scheduler_sha256": digest(scheduler), "dp_attn_sha256": digest(dp), "launch_sha256": digest(launch)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "dp_source"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(**{k: v.resolve(strict=True) for k, v in vars(args).items()}), indent=2))
