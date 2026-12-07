"""Stage an isolated diagnostic launch from the measured shared-KV capsule."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil


MANIFEST_SHA = "ac329a4107d19e92e95c42517aeb8bad89d451716f6c75157af479af97f3bbd3"
LAUNCH_SHA = "b41042932a74e3e3cb046de84f7dd7244b8b756c58d6e4dcb1443b0e1f4926ca"
RUNNER_SHA = "6f6e298b434fce3b51b3c1972dfade64c58cc41338b142b3f470d75607cc2658"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one launcher entry for {old}")
    return text.replace(old, new)


def stage(capsule, output):
    launch_path = capsule / "grouped-launch.sh"
    runner_path = capsule / "run-xllm-grouped-recovery.sh"
    for path, expected in (
        (capsule / "runtime.sha256", MANIFEST_SHA),
        (launch_path, LAUNCH_SHA),
        (runner_path, RUNNER_SHA),
    ):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected measured-capsule file: {path.name}")
    launch = replace_once(
        launch_path.read_text(),
        "for rank in $(seq 0 15); do",
        'mkdir -p "$XLLM_RUN_DIR/profile"\n'
        'common+=(--enable_online_profile=true --profile_backend=ascend "--profile_dir=$XLLM_RUN_DIR/profile")\n\n'
        "for rank in $(seq 0 15); do",
    )
    runner = runner_path.read_text()
    runner = replace_once(runner, 'rank_launcher="$grouped_runtime/grouped-launch.sh"',
                         'rank_launcher="$driver/grouped-profile-launch.sh"')
    runner = replace_once(runner, 'printf \'%s\\n\' "$run" >"$pointer.next"',
                         'pointer="$driver/active-diagnostic.path"\nprintf \'%s\\n\' "$run" >"$pointer.next"')
    head, anchor, _ = runner.partition('[[ -z "$local_smoke_stage" || "$local_acl_bench" == 1 ]] || exit 0\n')
    if not anchor or "run_xllm_aisbench.py" not in runner[len(head):]:
        raise ValueError("Expected an explicit diagnostic boundary before the AISBench phase")
    runner = head + (
        'timeout --kill-after=15 3100 python3 -B "$driver/collect_xllm_decode_profile.py" \\\n'
        '    "$run" "$root/datasets-verified/warmup_input_32768.jsonl"\n'
    )
    (output / "grouped-profile-launch.sh").write_text(launch)
    (output / "run-grouped-profile.sh").write_text(runner)
    shutil.copyfile(capsule / "prepare_xllm_context.py", output / "prepare_xllm_context.py")
    shutil.copyfile(Path(__file__).with_name("collect_xllm_decode_profile.py"), output / "collect_xllm_decode_profile.py")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capsule", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    stage(args.capsule.resolve(strict=True), args.output.resolve(strict=True))
