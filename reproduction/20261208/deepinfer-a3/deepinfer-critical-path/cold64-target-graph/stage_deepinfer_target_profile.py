"""Bind the target profiler to the qualified DeepInfer model_runner and wrapper."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile


SOURCE_SHA = "9e2e18d136c9e0c9f23905ff994e9d23afaa94aa7a133d425e7fc1fc069033ef"
RUNNER = Path("deepinfer/worker/model_runner.py")


def install_source(text):
    key = "    @torch.inference_mode()\n    def execute_main_model(\n"
    start = text.index(key)
    left = text.index("        with (\n", start)
    right = text.index("        return MainModelOutput(\n", left)
    existing = text[left:right]
    if existing.count("self.cuda_graph_runner.replay(cuda_graph_used)") != 1:
        raise ValueError("Unexpected graph replay allocation boundary")
    before = "                model_output = self.cuda_graph_runner.replay(cuda_graph_used)\n"
    replacement = """                with (target_marker if target_marker is not None else nullcontext()):
                    model_output = self.cuda_graph_runner.replay(cuda_graph_used)
"""
    block = existing.replace(before, replacement, 1)
    outer = """        from contextlib import nullcontext
        from profile_deepinfer_target import profile_context

        capture_eligible = self.is_driver_worker and run_cuda_graph and not input_metadata.is_prompt
        with profile_context(capture_eligible, graph_size, input_metadata.num_reqs) as target_marker:
"""
    return text[:left] + outer + "".join("    " + line if line.strip() else line
                                          for line in block.splitlines(keepends=True)) + text[right:]


def stage(tree, launch):
    path = tree / RUNNER
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Model runner does not match the cold-64K device receipt")
    source = install_source(raw.decode())
    compile(source, path.name, "exec")
    content = launch.read_text()
    anchor = "    -e DEEPINFER_TASK18_DECODE_STEP_TRACE_DIR=/run-task/decode-step-trace\n"
    if content.count(anchor) != 1:
        raise ValueError("Expected the qualified per-step observer's launch wrapper")
    launch.write_text(content.replace(anchor, anchor +
        "    -e DEEPINFER_TASK18_TARGET_PROFILE_DIR=/run-task/target-profile\n", 1))
    path.write_text(source)
    probe = Path(__file__).with_name("profile_deepinfer_target.py")
    copyfile(probe, tree / probe.name)
    return {"original_sha256": SOURCE_SHA, "model_runner_sha256": sha256(path.read_bytes()).hexdigest(),
            "profile_probe_sha256": sha256(probe.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("launch", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
