"""Add the phase probe to a private copy of the audited DeepInfer control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


ENGINE = Path("packed-source/deepinfer/engine/llm_engine.py")
LAUNCH = Path("run_deepinfer_pr285_single.sh")
ENGINE_SHA256 = "a636d60ca5711f6b7c21e68370c3bd9c2de6fc3f4439a7429ca4f572f0edeebe"
LAUNCH_SHA256 = "2fb526ed65d278e396a655924a467890569a3c8c87e237cf530dfafab1dcc8c2"


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected source anchor: {anchor.strip()}")
    return code.replace(anchor, replacement, 1)


def prepare(source, target):
    if checksum(source / ENGINE) != ENGINE_SHA256 or checksum(source / LAUNCH) != LAUNCH_SHA256:
        raise ValueError("The source differs from the cold 128K original control")
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    files = Path(__file__).parent
    relative_hook = Path("packed-source/deepinfer/ascend_910c/runtime/task18_phase_window.py")
    shutil.copyfile(files / "phase_window.py", target / relative_hook)
    shutil.copyfile(files / "drive_phase_trace.py", target / "drive_phase_trace.py")

    engine = target / ENGINE
    init = '        self._run_workers("load_model", skip_load=self.model_config.load_format == "dummy")\n'
    code = replace_once(engine.read_text(), init, '''        from deepinfer.ascend_910c.runtime.task18_phase_window import PhaseWindow

        self._task18_phase_trace = PhaseWindow.from_environment(self.driver_worker.global_rank)
''' + init)
    forward = "        request_outputs = self._execute_model_async_step(seq_metadata_list, scheduler_outputs)\n"
    code = replace_once(code, forward, '''        if self._task18_phase_trace is None:
            request_outputs = self._execute_model_async_step(seq_metadata_list, scheduler_outputs)
        else:
            request_outputs = self._task18_phase_trace.run(
                lambda: self._execute_model_async_step(seq_metadata_list, scheduler_outputs),
                is_prompt=scheduler_outputs.prompt_run, is_placeholder=scheduler_outputs.is_empty(),
                sequences=len(seq_metadata_list), query_rows=sum(seq.seqlen_q for seq in seq_metadata_list),
            )
''')
    compile(code, str(engine), "exec")
    engine.write_text(code)

    launch = target / LAUNCH
    flag = "  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=18690"
    code = replace_once(launch.read_text(), flag,
                        "  -e DEEPINFER_TASK18_PHASE_TRACE_DIR=/run-task/phase-windows \\\n" + flag)
    smoke = '[[ "$mode" != smoke ]] || exit 0\n'
    code = replace_once(code, smoke, '''if [[ "$mode" == smoke ]]; then
  printf '%s\\n' "$out" >"$launcher_dir/diagnostic.run"
  python3 -B "$launcher_dir/drive_phase_trace.py" "$root/datasets-verified/formal_input_131072.jsonl" \\
    "$out/phase-windows" http://127.0.0.1:18538/v1/completions >"$out/phase-trace-receipt.json.next"
  mv -- "$out/phase-trace-receipt.json.next" "$out/phase-trace-receipt.json"
  exit 0
fi
''')
    launch.write_text(code)

    expected = {ENGINE, LAUNCH, relative_hook, Path("drive_phase_trace.py")}
    def manifest(root):
        return {p.relative_to(root): checksum(p) for p in root.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}
    before, after = manifest(source), manifest(target)
    if {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)} != expected:
        raise ValueError("Unexpected changes outside the diagnosis entry and its local probe")
    return {"files": {str(p): after[p] for p in sorted(expected)}, "frozen_context_tokens": 131072,
            "diagnostic_output_tokens": 128, "additional_network_listeners": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source.resolve(strict=True), args.target.resolve()), indent=2))
