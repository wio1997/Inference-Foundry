"""Apply the checked QLI and mHC geometry for the 24K global Prefill batch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def revise(path, edits):
    code = path.read_text()
    for old, new, count in edits:
        if code.count(old) != count:
            raise ValueError(f"Unexpected source in {path.name}: {old}")
        code = code.replace(old, new)
    compile(code, str(path), "exec")
    path.write_text(code)


def prepare(stage):
    stage = stage.resolve(strict=True)
    readiness = stage / "peer-support/recipe/check_ready.py"
    runtime = stage / "runtime"
    benchmark = runtime / "run_benchmark.py"
    mhc_model = runtime / "continuation_G133_fixed_sampling_256K_20261116/candidate/deepseek_v4_mhc.py"
    helper = Path(__file__).with_name("prepare_qli_40k.py")
    expected = {
        readiness: "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70",
        benchmark: "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933",
        mhc_model: "2b2aa72a62953d43c50bab00bfa7b46c96284411724023a474afa4589a2fa43b",
        helper: "aa44094ff52e89e73be59960dafe6a83c57832ee9e3ac4339931385c31e046dc",
    }
    for path, digest in expected.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source digest for {path.name}")

    revise(readiness, [("\"chunked_prefill_size\": 8192,", "\"chunked_prefill_size\": 6144,", 1)])
    revise(benchmark, [("cfg['chunked_prefill_size']==8192", "cfg['chunked_prefill_size']==6144", 1)])
    qli = run_path(str(helper))["prepare"](runtime, chunk_rows=6144)
    revised = {readiness, benchmark, mhc_model, *(runtime / name for name in qli)}
    revise(mhc_model, [("x.shape[0] >= 2048", "(x.shape[0] == 1536 or x.shape[0] >= 2048)", 7)])
    revise(benchmark, [("h['rows']>=2048", "h['rows']==1536", 1), ("e['rows']>=2048", "e['rows']==1536", 1)])
    # JSONL framing uses LF. Unicode paragraph separators can occur in an output string.
    for name, occurrences in {
        "validate_requests.py": 1,
        "accept_completed_native_profiles.py": 2,
        "analyze_stream_timeline.py": 1,
        "verify_timestamps.py": 1,
    }.items():
        path = runtime / name
        revise(path, [("detail.read_text().splitlines()", "detail.read_text().split('\\n')", occurrences)])
        revised.add(path)
    return {str(path.relative_to(stage)): sha256(path.read_bytes()).hexdigest() for path in sorted(revised)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.stage), indent=2))
