"""Compile a CPU probe with the benchmark toolchain and the rebased cache archives."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import ARCHIVES


MAIN_OBJECT = "xllm/CMakeFiles/xllm.dir/xllm.cpp.o"


def check(build, baseline_target, scheduler, stage, bridge):
    linked = stage / "linked"
    previous = json.loads((stage / "link.json").read_bytes())
    assert digest(linked / "xllm") == previous["engine_sha256"]
    assert digest(scheduler / ARCHIVE.name) == previous["scheduler_archive_sha256"]
    exe = stage / "native-grouped-qli-probe"
    obj = exe.with_suffix(".o")
    args = command(build, MAIN_OBJECT)
    src, = (i for i, value in enumerate(args) if value.endswith("/xllm/xllm.cpp"))
    args[src] = str(stage / "probe_native_grouped_qli.cpp")
    replace_option(args, "-o", obj)
    if "-MF" in args:
        replace_option(args, "-MF", obj.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)

    substitutes = {(build / ARCHIVE).resolve(): scheduler / ARCHIVE.name}
    for archive in ARCHIVES.values():
        new = linked / archive.name
        assert digest(new) == previous["archives"][archive.name]["new_sha256"]
        substitutes[(build / archive).resolve()] = new
    seen = set()
    link = command(build, baseline_target)
    link[link.index(MAIN_OBJECT)] = str(obj)
    for i, arg in enumerate(link):
        if arg.endswith(".a") and (old := (build / arg).resolve()) in substitutes:
            link[i] = str(substitutes[old])
            seen.add(old)
        elif arg.startswith("-Wl,--dependency-file="):
            link[i] = f"-Wl,--dependency-file={exe.with_suffix('.link.d')}"
        elif arg.startswith(("-Wl,-rpath,", "-Wl,-rpath=")):
            link[i] = arg.replace(r"\$ORIGIN", "$ORIGIN")
    assert seen == set(substitutes)
    replace_option(link, "-o", exe)
    subprocess.run(link, cwd=build, check=True)

    tests = (
        ("acl_auto", "acl", "auto", False, True),
        ("acl_int8_with_native_bridge", "acl", "int8", True, True),
        ("acl_int8_missing_native_bridge", "acl", "int8", False, False),
        ("eager_int8_with_native_bridge", "eager", "int8", True, False),
    )
    results = {}
    for name, mode, dtype, present, allowed in tests:
        env = os.environ | {"XLLM_V41_DSPARK_ACL_TRIAL": "1" if mode == "acl" else "0",
                            "XLLM_V41_DSPARK_EAGER_TRIAL": "1" if mode == "eager" else "0"}
        env.pop("XLLM_V41_NATIVE_ATTENTION_BINDING", None)
        if present:
            env["XLLM_V41_NATIVE_ATTENTION_BINDING"] = str(bridge.resolve(strict=True))
        result = subprocess.run([exe, mode, dtype], env=env, text=True, capture_output=True, timeout=35)
        log = stage / f"admission-{name}.log"
        log.write_text(result.stdout + result.stderr)
        if allowed:
            assert result.returncode == 0, name
            expected = {"capacity auto 256 128 10", "capacity int8 282 141 10"}
            assert expected <= set(result.stdout.splitlines()), name
        else:
            assert result.returncode == 97 and "Grouped INT8 requires the V4.1 ACL trial" in result.stderr, name
        results[name] = {"admitted": allowed, "code": result.returncode, "log_sha256": digest(log),
                         "capacity_checks": [line for line in result.stdout.splitlines() if line.startswith("capacity ")]}
    return {"scope": "Real Options validation, grouped cache budgeting and CPU tensor allocation, no NPU execution",
            "benchmark_candidate_sha256": previous["engine_sha256"], "native_probe_sha256": digest(exe),
            "cases": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for word in ("build", "baseline_target", "scheduler", "stage", "bridge"):
        cli.add_argument(word, type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.build, args.baseline_target, args.scheduler, args.stage, args.bridge), indent=2))
