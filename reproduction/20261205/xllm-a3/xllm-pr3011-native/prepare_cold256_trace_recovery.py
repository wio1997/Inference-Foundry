"""Keep a clean diagnostic window or seal the same engine's Triton cache."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys
from zoneinfo import ZoneInfo


ENGINE = "e30854397f842465a49695e8e776cadfae4780a3c9cf005c37b4669c0e0b4cbd"
IMAGE = "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"
MODEL = "95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3"
ENGRAM = "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603"


def recovery(args):
    job, run = args.trace, args.run
    if (job / "trace.exit").read_text().strip() == "0":
        return {"outcome": "original_trace_passed"}
    root = run / "aisbench"
    log = (job / "cold256.log").read_text(errors="replace")
    workload_rejected = (
        "Phases with compilation excluded from steady-state scoring:" in log
        or "Phases without verified cold-prefix admissions:" in log
    )
    if not workload_rejected:
        raise ValueError("The previous trace did not produce a known compile or cold-prefix rejection")
    scope = json.loads((root / "measurement_scope.json").read_bytes())
    if (scope["image_id"] != IMAGE
            or (run / "scheduler-engine.sha256").read_text().strip() != ENGINE
            or (run / "mega-moe-eager-overlay.sha256").read_text().strip() != MODEL
            or (run / "engram-eager-gate-overlay.sha256").read_text().strip() != ENGRAM):
        raise ValueError("The measured runtime identity differs from the qualified diagnostic recipe")
    ownership = [json.loads(line) for line in (root / "ownership.jsonl").read_text().splitlines()]
    if not ownership or any((row["task_pids"], row["foreign_processes"]) != (16, 0) for row in ownership):
        raise ValueError("The source has unaccounted device ownership")

    warm = root / "warmup_262144_validated.json"
    formal = root / "formal_262144_validated.json"
    report = json.loads(formal.read_bytes())
    accepted = report["request"]
    if (accepted["successful"], accepted["input_tokens"], accepted["output_tokens"],
            accepted["max_concurrency"]) != (32, 262144, 1024, 16):
        raise ValueError("The retained run did not finish the requested diagnostic workload")
    if not accepted["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("The diagnostic data set differs")
    clean_formal = report["steady_activity_passed"] and report["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    if clean_formal and not args.seal_clean_formal:
        trace = run_path(str(args.trace_reader))["audit"](
            run, args.completion_reader, ZoneInfo(args.server_timezone)
        )
        with (args.output / "cold256-prefill-decisions.json").open("x") as stream:
            json.dump(trace, stream, indent=2)
            stream.write("\n")
        return {"outcome": "clean_formal_diagnostic_only", "warmup_qualified": False,
                "requests_with_prefill_selection": trace["trace_requests_with_at_least_one_selection"]}

    # The fresh process reuses only compiler objects from its measured binary.
    runtime = args.output / "runtime"
    runtime.mkdir()
    identity_rows = {
        "xllm": ENGINE,
        "package-build": (run / "package-manifest.sha256").read_text().split()[0],
        "deepseek_v41.py": MODEL,
        "deepseek_v41_engram.py": ENGRAM,
    }
    (runtime / "runtime.sha256").write_text("".join(f"{value}  {name}\n" for name, value in identity_rows.items()))
    sys.path.insert(0, str(args.sealer.parent))
    sealer = run_path(str(args.sealer))
    identity = sealer["runtime_identity"](runtime, IMAGE, "int8")
    with redirect_stdout(sys.stderr):
        sealer["seal_compiler_cache"](run, identity, {"warmup": warm, "formal": formal},
                                     args.output / "triton-seed")
    return {"outcome": "compiler_seed_prepared", "source_formal_sha256": sha256(formal.read_bytes()).hexdigest(),
            "seed_manifest_sha256": sha256((args.output / "triton-seed/seed-manifest.json").read_bytes()).hexdigest(),
            "source_formal_cold_and_steady": clean_formal}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("trace", "run", "output", "trace_reader", "completion_reader", "sealer"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--server-timezone", required=True)
    parser.add_argument("--seal-clean-formal", action="store_true")
    print(json.dumps(recovery(parser.parse_args()), indent=2))
