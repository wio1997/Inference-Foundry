"""Relink the pinned xLLM engine with opt-in per-DP Prefill budgeting."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link
from relink_pr3011_decode_opportunity import ARCHIVE_SHA, ENGINE_SHA, linkage


SOURCE = Path("xllm/core/scheduler/continuous_scheduler.cpp")
OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/continuous_scheduler.cpp.o")
SOURCE_SHA = "8ad5d550ce1a5dfd58abe5d7358787721355b5d60cd447a087fec37e540ef6b9"


def once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"Unexpected source anchor: {before[:100]}")
    return code.replace(before, after, 1)


def render(code):
    code = once(code, "#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")
    code = once(code, "#include <memory>\n", "#include <memory>\n#include <string_view>\n")
    code = once(code, """  if (options_.enable_dp_fair_token_budget() && options_.dp_size() > 1 &&
      options_.instance_role() == InstanceRole::PREFILL) {
    const int32_t dp_size = options_.dp_size();
    int64_t per_group_cap = prefill_policy_.per_dp_group(
        options_.dp_size(), options_.instance_role());
""", """  static const bool colocated_fair_budget = [] {
    const char* value = std::getenv("XLLM_COLOCATED_DP_PREFILL_BUDGET");
    return value != nullptr && std::string_view(value) == "1";
  }();
  const bool colocated_prefill_fair_budget =
      colocated_fair_budget && !options_.enable_disagg_pd() &&
      options_.instance_role() == InstanceRole::DEFAULT &&
      options_.enable_chunked_prefill();
  if (options_.enable_dp_fair_token_budget() && options_.dp_size() > 1 &&
      (options_.instance_role() == InstanceRole::PREFILL ||
       colocated_prefill_fair_budget)) {
    const int32_t dp_size = options_.dp_size();
    // Reuse the Prefill-only budget calculation without changing the
    // instance role, the total budget or any of the Decode admission paths.
    int64_t per_group_cap =
        prefill_policy_.per_dp_group(dp_size, InstanceRole::PREFILL);
""")
    marker = "  policy_->schedule(state, budget, finished);\n"
    return once(code, marker, marker + """  if (colocated_prefill_fair_budget && !budget.dp_group_token_used.empty()) {
    const size_t largest_prefill_group =
        *std::max_element(budget.dp_group_token_used.begin(),
                          budget.dp_group_token_used.end());
    if (largest_prefill_group > 0) {
      LOG_FIRST_N(INFO, 8) << "Colocated fair Prefill token budget"
                           << " groups=" << options_.dp_size()
                           << " max_group=" << largest_prefill_group
                           << " group_cap=" << budget.dp_group_token_caps.front();
    }
  }
""")


def relink(source, stage):
    build = source / "build/cmake.linux-aarch64-cpython-312"
    original_engine = source / "build/lib.linux-aarch64-cpython-312/xllm/xllm"
    archive = (build / ARCHIVE).resolve(strict=True)
    original_source = source / SOURCE
    for path, expected in ((original_engine, ENGINE_SHA), (archive, ARCHIVE_SHA), (original_source, SOURCE_SHA)):
        if digest(path) != expected:
            raise ValueError(f"Unexpected pinned input: {path.name}")

    patched = stage / SOURCE.name
    patched.write_text(render(original_source.read_text()))
    obj = stage / OBJECT.name
    args = command(build, OBJECT)
    index, = (i for i, value in enumerate(args) if value == str(original_source))
    args[index] = str(patched)
    replace_option(args, "-o", obj)
    if "-MF" in args:
        replace_option(args, "-MF", obj.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)

    changed = stage / archive.name
    names = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    if names.count(obj.name) != 1:
        raise ValueError("Expected exactly one scheduler source object")
    shutil.copyfile(archive, changed)
    subprocess.run(["ar", "rcs", changed, obj], check=True)
    if subprocess.check_output(["ar", "t", changed], text=True).splitlines() != names:
        raise ValueError("The scheduler archive member list changed")
    for name in names:
        if name != obj.name:
            if subprocess.check_output(["ar", "p", archive, name]) != subprocess.check_output(["ar", "p", changed, name]):
                raise ValueError(f"An unrelated archive object changed: {name}")

    candidate = stage / "xllm"
    link(build, original_engine, {archive: changed}, candidate)
    if linkage(candidate) != linkage(original_engine):
        raise ValueError("The relinked engine changed its dependency or dynamic symbol interface")
    subprocess.run(["grep", "-aFq", "Colocated fair Prefill token budget", str(candidate)], check=True)
    return {
        "candidate_engine_sha256": digest(candidate), "baseline_engine_sha256": ENGINE_SHA,
        "candidate_source_sha256": digest(patched), "candidate_object_sha256": digest(obj),
        "candidate_scheduler_sha256": digest(changed), "unrelated_scheduler_members_unchanged": len(names) - 1,
        "baseline_library_and_symbol_interface_reproduced": True,
        "runtime_switch": "XLLM_COLOCATED_DP_PREFILL_BUDGET",
    }


if __name__ == "__main__":
    print(json.dumps(relink(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:])), indent=2))
