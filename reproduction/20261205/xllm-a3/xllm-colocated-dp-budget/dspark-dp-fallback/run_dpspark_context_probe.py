"""Verify DSpark hidden-state output using the fixed ARM64 xLLM build."""

import argparse
import json
from pathlib import Path
import subprocess

from build_xllm_scheduler_overlay import command, digest, replace_option


SPECULATIVE_OBJECT = Path(
    "xllm/core/framework/speculative/CMakeFiles/speculative.dir/draft_extend_input.cpp.o")
WORKER_OBJECT = Path("xllm/core/runtime/CMakeFiles/runtime.dir/llm_worker_impl.cpp.o")
MAIN_OBJECT = "xllm/CMakeFiles/xllm.dir/xllm.cpp.o"


def compile_object(build, target, source, output):
    args = command(build, target)
    index, = (i for i, arg in enumerate(args) if arg.endswith("/" + target.name.removesuffix(".o")))
    original_directory = Path(args[index]).parent
    args[index:index + 1] = ["-iquote", str(original_directory), str(source)]
    replace_option(args, "-o", output)
    if "-MF" in args:
        replace_option(args, "-MF", output.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    fixture = stage / "probe_dpspark_context.cpp"
    fixture_object = stage / "probe_dpspark_context.cpp.o"
    speculative_source = stage / "draft_extend_input.cpp"
    speculative_object = stage / SPECULATIVE_OBJECT.name
    worker_source = stage / "llm_worker_impl.cpp"
    worker_object = stage / WORKER_OBJECT.name
    compile_object(args.build, SPECULATIVE_OBJECT, fixture, fixture_object)
    compile_object(args.build, SPECULATIVE_OBJECT, speculative_source, speculative_object)

    args_link = command(args.build, args.target)
    main_index, = (i for i, arg in enumerate(args_link) if arg == MAIN_OBJECT)
    args_link[main_index:main_index + 1] = [str(fixture_object), str(speculative_object)]
    args_link = [
        f"-Wl,--dependency-file={stage / 'probe.link.d'}"
        if arg.startswith("-Wl,--dependency-file=") else
        arg.replace(r"\$ORIGIN", "$ORIGIN")
        if arg.startswith(("-Wl,-rpath,", "-Wl,-rpath=")) else arg
        for arg in args_link
    ]
    executable = stage / "probe_context"
    replace_option(args_link, "-o", executable)
    subprocess.run(args_link, cwd=args.build, check=True)
    with (stage / "probe_context.log").open("wb") as log:
        subprocess.run([executable], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=120)

    compile_object(args.build, WORKER_OBJECT, worker_source, worker_object)
    result = {"fixture_sha256": digest(fixture), "fixture_exit": 0,
              "speculative_source_sha256": digest(speculative_source),
              "speculative_object_sha256": digest(speculative_object),
              "worker_source_sha256": digest(worker_source),
              "worker_object_sha256": digest(worker_object)}
    (stage / "probe-receipt.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
