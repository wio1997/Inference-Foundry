"""Bind the existing pure-Decode sampler to the selected cold-128K SGLang arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from stage_fuseep_batch_validation_formal import immutable_inputs


IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
CONTROL = "66611dfd1dc324c568cf9e4d42a9f4e3f35966136162d9e36a296a52460a819a"
ACCEPTED = "6b0f38e37d426c7d062faed8ef7fd7a72c38c438d0dd6b36adaa0664cc97f201"
SCHEDULER = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
TOOLS = {
    "scheduler.py": "f6d8f9105d002c662a3eed8f06f9d127cc7fb2ebf02b4178277a34ea8e5302f7",
    "sglang_scheduler_trace.py": "5fac5edc5870475d0d31282c13063d4892b95c9ad1e873dd56314a36764ecc21",
    "profile_member.py": "94b0c3878a78b94a41f5d8b2b53b014f53e775d5d192c1fc20ddfe0d645d50a5",
    "serving_completions.py": "2626ada401217b50511df4aec91ea25da63fcccfc677a630bf068f753c8ba06b",
}
SERVER = "/sgl-workspace/sglang/python"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(control, output, tools, target_file):
    assert not any(output.iterdir())
    assert (control / "formal.exit").read_text().strip() == "0"
    assert digest(control / "launch.sh") == CONTROL
    target = json.loads(target_file.read_bytes())
    assert (target["input_tokens"], target["measurement_receipt_sha256"], target["warmup_identity_matches"]) == (
        131072, ACCEPTED, 0,
    )
    for name, expected in TOOLS.items():
        assert digest(tools / name) == expected
    args = shlex.split((control / "launch.sh").read_text())
    option = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (item[len(option):] for item in args if item.startswith(option))
    definition = json.loads((control / "runtime" / Path(plan).relative_to("/task")).read_text())
    files, cache = immutable_inputs(control, output, args, Path(definition["output_dir"]).relative_to("/task"))
    trace = output / "trace-overlay"
    trace.mkdir()
    (output / "runtime/request-trace").mkdir(parents=True)
    (output / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    for name in TOOLS:
        copy2(tools / name, trace / name)
        compile((trace / name).read_bytes(), name, "exec")

    for i, item in enumerate(args):
        if i and args[i - 1] == "-v":
            host, inside, *flags = item.split(":")
            source = Path(host)
            if source.is_relative_to(control):
                suffix = source.relative_to(control)
                candidate = output / suffix
                if source.is_dir():
                    candidate.mkdir(parents=True, exist_ok=True)
                candidate.resolve(strict=True).relative_to(output)
                args[i] = ":".join([str(candidate), inside, *flags])
    index, = (i for i, item in enumerate(args) if item.endswith("/managers/scheduler.py:ro"))
    native, dest, flag = args[index].split(":")
    assert digest(Path(native)) == SCHEDULER
    args[index] = f"{trace / 'scheduler.py'}:{dest}:{flag}"
    image_at = args.index(IMAGE)
    args[image_at:image_at] = [
        "-v", f"{trace / 'sglang_scheduler_trace.py'}:{SERVER}/sglang_scheduler_trace.py:ro",
        "-v", f"{trace / 'profile_member.py'}:{SERVER}/profile_member.py:ro",
        "-v", f"{trace / 'serving_completions.py'}:{SERVER}/sglang/srt/entrypoints/openai/serving_completions.py:ro",
        "-e", "SGLANG_SHORT_DECODE_PROFILE=1",
        "-e", f"SGLANG_REQUEST_TRACE_RID={target['target_request_id']}",
        "-e", f"SGLANG_TASK18_TRACE_PROMPT_SHA256={target['input_sha256']}",
        "-e", "SGLANG_REQUEST_TRACE_DIR=/task/request-trace",
    ]
    name = f"task18-sglang-cold128-decode-profile-{output.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = name
    label_at, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[label_at] = f"task18.run={name}"
    assert args[-1] == shlex.split((control / "launch.sh").read_text())[-1]
    (output / "name").write_text(name + "\n")
    launcher = output / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review_path = output / "launch-review.json"
    review = json.loads(review_path.read_text())
    review["formal_launch_sha256"] = digest(launcher)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    manifest = output / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    additions = [str(path.relative_to(output)) for path in trace.iterdir()]
    for name in ["name", "launch.sh", "launch-review.json", *additions]:
        entries[name] = digest(output / name)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--quiet", "--strict", manifest.name], cwd=output, check=True)
    return {
        "scope": "冷 128K 原冻结请求重放。目标请求命中本地 C4 且全局无 Extend 时采一次 TP 首 rank。",
        "same_serving_arguments": True, "frozen_input_files": files, "compiled_seed_files": cache,
        "control_launch_sha256": CONTROL, "diagnostic_launch_sha256": digest(launcher),
        "target": target, "instrumentation_sha256": TOOLS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "output", "tools", "target_file"):
        parser.add_argument(field, type=Path)
    print(json.dumps(prepare(*(path.resolve(strict=True) for path in vars(parser.parse_args()).values())),
                     ensure_ascii=False, indent=2))
