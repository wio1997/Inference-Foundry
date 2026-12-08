"""Relink the measured xLLM engine with an opt-in colocated DP Prefill cap."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from textwrap import indent

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link
from relink_pr3011_decode_opportunity import linkage
from relink_pr3011_dp_budget_with_dspark import replace_members, verify_queue
from run_dpspark_context_probe import MAIN_OBJECT, SPECULATIVE_OBJECT, WORKER_OBJECT


ENGINE_SHA = "824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633"
SCHEDULER_SHA = "cd953e26116e1b5ab0d8d7e9dd21bdf092ca0779727fbc0b6c20c5ce4674b2a7"
SOURCE_SHAS = {
    "xllm/core/scheduler/continuous_scheduler.cpp": "8ad5d550ce1a5dfd58abe5d7358787721355b5d60cd447a087fec37e540ef6b9",
    "xllm/core/scheduler/scheduler_policy.cpp": "ac4392f0378b64ab105f0785f193bfd6868f7eebc212fad6280d48544791abad",
    "xllm/core/framework/speculative/draft_extend_input.h": "3858501c2838708a4722f2556e9934787246422d662c6ae1289aae9d89939dba",
    "xllm/core/framework/speculative/draft_extend_input.cpp": "6f6ca935f8cfbbaee6112bc0bfda5d8ec957d94b1979c80ae39831d714514195",
    "xllm/core/runtime/llm_worker_impl.cpp": "670d2b4b4360130b89d99159ae2177d656d7e2383b9175b437fd6c59aa655fa1",
}
SCHEDULER_DIR = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir")
GATE = '''static const bool colocated_budget_enabled = [] {
  const char* flag = std::getenv("XLLM_COLOCATED_DP_PREFILL_BUDGET");
  return flag != nullptr && flag[0] == '1' && flag[1] == '\\0';
}();'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Frozen source anchor differs: {old.strip()}")
    return source.replace(old, new, 1)


def prepare(source, stage):
    overlay = stage / "overlay"
    for relative, expected in SOURCE_SHAS.items():
        original = source / relative
        if digest(original) != expected:
            raise ValueError(f"Frozen source differs: {relative}")
        target = overlay / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    for patch in ("scheduler_policy.patch", "dspark-fallback-context.patch"):
        subprocess.run(["git", "apply", "--check", stage / patch], cwd=overlay, check=True)
        subprocess.run(["git", "apply", stage / patch], cwd=overlay, check=True)

    scheduler = overlay / "xllm/core/scheduler/continuous_scheduler.cpp"
    text = replace_once(scheduler.read_text(), "#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")
    old = """  if (options_.enable_dp_fair_token_budget() && options_.dp_size() > 1 &&
      options_.instance_role() == InstanceRole::PREFILL) {"""
    new = indent(GATE, "  ") + """
  const bool disaggregated_prefill = options_.instance_role() == InstanceRole::PREFILL;
  const bool colocated_prefill = colocated_budget_enabled && !options_.enable_disagg_pd();
  if (options_.enable_dp_fair_token_budget() && options_.dp_size() > 1 &&
      (disaggregated_prefill || colocated_prefill)) {"""
    text = replace_once(text, old, new)
    text = replace_once(text, "options_.dp_size(), options_.instance_role());",
                        "options_.dp_size(), InstanceRole::PREFILL);")
    text = replace_once(text, "    budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);\n",
                        """    budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);
    if (colocated_prefill && !disaggregated_prefill) {
      LOG_FIRST_N(INFO, 1) << "Colocated cold32 Prefill tokens per DP group: " << per_group_cap;
    }
""")
    scheduler.write_text(text)

    worker = overlay / "xllm/core/runtime/llm_worker_impl.cpp"
    text = replace_once(worker.read_text(), "#include <memory>\n", "#include <cstdlib>\n#include <memory>\n")
    text = replace_once(text, "      const bool target_decode_fallback =\n          !options_.is_draft_engine() &&",
                        indent(GATE, "      ") +
                        "\n      const bool target_decode_fallback =\n          colocated_budget_enabled && !options_.is_draft_engine() &&")
    worker.write_text(text)
    return overlay


def compile_object(build, target, source, output, overlay):
    args = command(build, target)
    index, = (i for i, arg in enumerate(args) if arg.endswith("/" + target.name.removesuffix(".o")))
    original_directory = Path(args[index]).parent
    args[index:index + 1] = ["-iquote", str(original_directory), str(source)]
    compiler, = (i for i, arg in enumerate(args) if Path(arg).name == "c++")
    args[compiler+1:compiler+1] = ["-I", str(overlay / "xllm")]
    replace_option(args, "-o", output)
    if "-MF" in args:
        replace_option(args, "-MF", output.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)


def verify_dspark(build, original, stage, replacements, overlay):
    obj = stage / "probe_dpspark_context.cpp.o"
    compile_object(build, SPECULATIVE_OBJECT, stage / "probe_dpspark_context.cpp", obj, overlay)
    args = command(build, original)
    index, = (i for i, a in enumerate(args) if a == MAIN_OBJECT)
    args[index] = str(obj)
    seen = set()
    for index, value in enumerate(args):
        if value.endswith(".a") and (archive := (build / value).resolve()) in replacements:
            args[index] = str(replacements[archive])
            seen.add(archive)
        elif value.startswith(("-Wl,-rpath,", "-Wl,-rpath=")):
            args[index] = value.replace(r"\$ORIGIN", "$ORIGIN")
        elif value.startswith("-Wl,--dependency-file="):
            args[index] = f"-Wl,--dependency-file={stage / 'dspark-probe.link.d'}"
    if seen != set(replacements):
        raise ValueError("The DSpark CPU test did not use all changed archives")
    executable = stage / "probe_context"
    replace_option(args, "-o", executable)
    subprocess.run(args, cwd=build, check=True)
    with (stage / "probe_context.log").open("wb") as log:
        subprocess.run([executable], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)


def relink(parent, stage):
    source = parent / "source"
    build = source / "build/cmake.linux-aarch64-cpython-312"
    original = source / "build/lib.linux-aarch64-cpython-312/xllm/xllm"
    baseline = parent / "xllm"
    scheduler = parent / "libscheduler.a"
    if (digest(baseline), digest(scheduler)) != (ENGINE_SHA, SCHEDULER_SHA):
        raise ValueError("Unrecognized baseline engine or scheduler archive")
    overlay = prepare(source, stage)
    targets = {
        SCHEDULER_DIR / "continuous_scheduler.cpp.o": "xllm/core/scheduler/continuous_scheduler.cpp",
        SCHEDULER_DIR / "scheduler_policy.cpp.o": "xllm/core/scheduler/scheduler_policy.cpp",
        SPECULATIVE_OBJECT: "xllm/core/framework/speculative/draft_extend_input.cpp",
        WORKER_OBJECT: "xllm/core/runtime/llm_worker_impl.cpp",
    }
    for target, relative in targets.items():
        compile_object(build, target, overlay / relative, stage / target.name, overlay)
    archives = {
        ARCHIVE: (scheduler, [stage / "continuous_scheduler.cpp.o", stage / "scheduler_policy.cpp.o"]),
        "xllm/core/framework/speculative/libspeculative.a": (None, [stage / SPECULATIVE_OBJECT.name]),
        "xllm/core/runtime/libruntime.a": (None, [stage / WORKER_OBJECT.name]),
    }
    replacements, preserved = {}, {}
    for name, (before, objects) in archives.items():
        reference = (build / name).resolve(strict=True)
        after = stage / reference.name
        preserved[reference.name] = replace_members(before or reference, objects, after)
        replacements[reference] = after
    verify_queue(build, original, stage, replacements)
    verify_dspark(build, original, stage, replacements, overlay)
    engine = stage / "xllm"
    link(build, original, replacements, engine)
    dependencies, paths, exports = linkage(engine)
    old_dependencies, old_paths, old_exports = linkage(baseline)
    if dependencies != old_dependencies or paths != old_paths or not set(old_exports).issubset(exports):
        raise ValueError("The candidate changed library resolution or removed an interface")
    return {"baseline_engine_sha256": ENGINE_SHA, "engine_sha256": digest(engine),
            "preserved_archive_members": preserved,
            "patched_source_sha256": {name: digest(overlay/name) for name in SOURCE_SHAS},
            "cpu_probe_sha256": {name: digest(stage/name) for name in ("probe_queue.log", "probe_context.log")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(relink(args.parent.resolve(strict=True), args.stage.resolve(strict=True)), indent=2))
