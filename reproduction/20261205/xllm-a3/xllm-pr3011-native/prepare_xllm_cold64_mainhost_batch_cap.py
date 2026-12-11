"""Limit the existing main-host recipe to two 8192-token Prefill chunks per batch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


RANK_SHA = "1c14db441013e759a355c2e265b136136f92d2347596e3d8a5343b085830fb30"
RUNNER_SHA = "25351ffc60844f8b4428f4a45072242258f20b51d02f7f1e3e2c4014682b19c3"
TRIAL_SHA = "04c6c30afa06a140e59cc42213d203f5fb31fdf0681b706ad981d506da700a74"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_once(text, anchor, replacement):
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, replacement, 1)


def bind(stage):
    runtime = stage / "runtime/runtime.sha256"
    seed = stage / "triton-seed/seed-manifest.json"
    data = json.loads(seed.read_bytes())
    assert data["identity"]["runtime_manifest_sha256"] == digest(runtime)
    ranks = stage / "launch-xllm-batch16384.sh"
    with runtime.open("a") as stream:
        stream.write(f"{digest(ranks)}  {ranks.name}\n")
    data["identity"]["runtime_manifest_sha256"] = digest(runtime)
    temporary = seed.with_suffix(".batch16384-next")
    with temporary.open("x") as output:
        output.write(json.dumps(data, indent=2) + "\n")
    temporary.replace(seed)
    return {"runtime_manifest_sha256": digest(runtime), "mounted_rank_launcher_sha256": digest(ranks)}


def stage_recipe(stage, root):
    rank_source = root / "launch_xllm_pr2844_ranks.sh"
    runner_source = stage / "run_xllm_cann93_bench.sh"
    trial_source = stage / "run_cold64_dynamic_swa_mainhost.sh"
    assert digest(rank_source) == RANK_SHA and digest(runner_source) == RUNNER_SHA and digest(trial_source) == TRIAL_SHA
    ranks = stage / "launch-xllm-batch16384.sh"
    with ranks.open("x") as output:
        output.write(replace_once(rank_source.read_text(), "--max_tokens_per_batch=32768", "--max_tokens_per_batch=16384"))
    launcher = root / f"run-pinned-dynamic-batch16384-{stage.name.rsplit('.', 1)[-1]}.sh"
    anchor = "python_overlays=()\n"
    runner = replace_once(runner_source.read_text(), anchor, anchor + '''rank_override=$(realpath -e "${TASK18_XLLM_BATCH_RANK_LAUNCH:?}")
[[ "$rank_override" == "$root/pr3011-cold-tier."*/launch-xllm-batch16384.sh ]]
python_overlays+=(-v "$rank_override:$root/launch_xllm_pr2844_ranks.sh:ro")
''')
    with launcher.open("x") as file:
        file.write(runner)
    runner_source.write_text(runner)
    trial = stage / "run_cold64_batch16384_mainhost.sh"
    marker = 'python3 -B prepare_xllm_cold64_mainhost_replay.py seed "$stage" "$root" "$engram" >portable-seed-binding.json\n'
    rendered = replace_once(trial_source.read_text(), marker, marker + '''python3 -B prepare_xllm_cold64_mainhost_batch_cap.py bind "$stage" >batch-cap-seed-binding.json
export TASK18_XLLM_BATCH_RANK_LAUNCH="$stage/launch-xllm-batch16384.sh"
''')
    with trial.open("x") as file:
        file.write(rendered)
    (stage / "runner.path").write_text(str(launcher) + "\n")
    return {"previous_max_tokens_per_batch": 32768, "candidate_max_tokens_per_batch": 16384,
            "rank_launcher_sha256": digest(ranks), "runner_sha256": digest(launcher), "trial_sha256": digest(trial)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="action", required=True)
    build = children.add_parser("stage")
    build.add_argument("stage", type=Path)
    build.add_argument("root", type=Path)
    bind_cli = children.add_parser("bind")
    bind_cli.add_argument("stage", type=Path)
    args = parser.parse_args()
    result = bind(args.stage) if args.action == "bind" else stage_recipe(args.stage, args.root)
    print(json.dumps(result, indent=2))
