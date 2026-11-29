"""Stage the pinned 0.32.0rc1 comparison and emit its observed launch command."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("previous_reproduction", HERE.parent / "reproduce.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def launch_args(engine, runtime, model, name):
    args = previous.load(HERE / "deployment" / f"{engine}-docker.json")
    for i, value in enumerate(args):
        if i and args[i - 1] == "-v":
            args[i] = value.replace("<TASK_ROOT>", str(runtime), 1).replace("<MODEL_ROOT>", str(model), 1)
        elif i and args[i - 1] == "--name" and name:
            args[i] = name
    return args


def stage(engine, runtime, model, skip_datasets):
    previous.stage(engine, runtime, model, skip_datasets)
    files = {f"run_benchmark_{engine}.py": "run_benchmark.py", "steady_activity.py": "steady_activity.py"}
    pinpath = runtime / "asset-plan.json"
    plan = previous.load(pinpath)
    for source, name in files.items():
        target = runtime / name
        shutil.copyfile(HERE / "runtime" / source, target)
        plan["files"][name] = previous.sha(target)
    previous.write(pinpath, plan)
    args = launch_args(engine, runtime, model, None)
    for i, value in enumerate(args):
        if i and args[i - 1] == "-e":
            key, path = value.split("=", 1)
            if key in previous.CACHE_ENVS and path.startswith("/task/"):
                (runtime / path.removeprefix("/task/")).mkdir(parents=True, exist_ok=True)


def check_files(engine, runtime, model, args):
    previous.check_files(engine, runtime, model, args)
    image = args[args.index("--entrypoint") + 2]
    actual = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", image],
        text=True, timeout=25,
    ).strip()
    assert actual == f"{image} arm64", actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "build", "command"))
    parser.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--skip-datasets", action="store_true")
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument("--name")
    args = parser.parse_args()
    runtime, model = args.runtime_root.resolve(), args.model_path.resolve()
    if args.action == "stage":
        stage(args.engine, runtime, model, args.skip_datasets)
    elif args.action == "build":
        assert args.engine == "sglang", "The vLLM release image runs without a source overlay"
        assert previous.load(runtime / "asset-plan.json")["files"]["run_benchmark.py"] == previous.sha(
            HERE / "runtime/run_benchmark_sglang.py"
        )
        previous.build(runtime)
    else:
        argv = launch_args(args.engine, runtime, model, args.name)
        if args.check_files:
            check_files(args.engine, runtime, model, argv)
        print(shlex.join(argv))


if __name__ == "__main__":
    main()
