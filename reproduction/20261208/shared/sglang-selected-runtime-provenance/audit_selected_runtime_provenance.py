"""Bind donor-related settings and service evidence to the selected SGLang runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex

FLAGS = (
    "SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH",
    "SGLANG_NPU_ENGRAM_INT8_E8M0",
    "SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE",
    "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE",
    "SGLANG_DSV41_ROUTED_MEGA_MOE",
    "SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY",
    "SGLANG_NPU_QLI_QUERY_ROW_SHARD",
    "SGLANG_QLI_LOCAL_PREPARATION",
    "SGLANG_QLI_VIRTUAL_PAGES",
)
MOUNTS = {"a3_backend_candidate.py", "deepseek_v4.py", "fuseep_dsv41.py", "engram.py",
          "engram_gate.py", "deepseek_v4_hook.py", "forward_batch_info.py"}
TAIL = re.compile(r"TP(\d+).*A3 bounded replay Prefill full_rows=(\d+) tail_rows=(\d+) reuses_swa_pages=True")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect(root, run_id, profile, expected):
    candidate = root / "runtime/results/sglang" / run_id
    accepted = candidate / "accepted_phases.json"
    bundle = json.loads(accepted.read_text())
    formal = next(p for p in bundle["phase_checks"] if p["input_tokens"] == profile and p["phase"] == "formal")
    if abs(formal["output_tokens_per_s"] - expected) > 0.001 or formal["successful"] != 32:
        raise ValueError("Selected run does not match the matrix")
    if not formal["exact_actual_inputs_match_shared_dataset"] or formal["steady_activity"]["observed_activity"]:
        raise ValueError("Selected formal source is ineligible")

    launch = root / "launch.sh"
    args = shlex.split(launch.read_text())
    settings = {key: next((x[len(key) + 1:] for x in args if x.startswith(key + "=")), None) for key in FLAGS}
    if any(x is not None and not re.fullmatch(r"[0-9]+", x) for x in settings.values()):
        raise ValueError("An audited setting uses an unexpected value")
    files = {}
    for arg in args:
        if not arg.endswith(":ro"):
            continue
        source, dest, _ = arg.rsplit(":", 2)
        name = Path(dest).name
        if name in MOUNTS and Path(source).is_file():
            files[name] = hash_file(Path(source))

    qli_receipt = candidate / "actual_qli_warmup_pass.json"
    qli = json.loads(qli_receipt.read_text())
    qli_ranks = sorted(row["tp_rank"] for row in qli["workers"])
    if not qli["passed"] or qli_ranks != list(range(16)):
        raise ValueError("Missing verified QLI warmup ranks")
    log = root / "runtime/baseline/sglang/server.log"
    tail_matches = [tuple(map(int, match.groups())) for match in TAIL.finditer(log.read_text(errors="replace"))]
    ranks = sorted({rank for rank, _, _ in tail_matches})
    shapes = sorted({(rows, tail) for _, rows, tail in tail_matches})
    return {
        "input_tokens": profile,
        "selected_output_tps": expected,
        "accepted_phases_sha256": hash_file(accepted),
        "formal_details_sha256": formal["details_sha256"],
        "argv_source_sha256": hash_file(launch),
        "frozen_fusion_source_receipt_sha256": hash_file(root / "runtime/fusion-source-receipt.json"),
        "selected_flags": settings,
        "mounted_code_sha256": files,
        "bounded_swa_replay_seen_during_service": {"worker_ranks": ranks, "row_shapes": shapes},
        "qli_warmup": {"worker_ranks": qli_ranks, "receipt_sha256": hash_file(qli_receipt)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("selected", type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    by_tier = {x["input_tokens"]: x["measured"]["fused_sglang"]["output_tps"] for x in matrix["profiles"]}
    selections = json.loads(args.selected.read_text())
    records = [inspect(Path(row["root"]), row["run"], row["input_tokens"], by_tier[row["input_tokens"]])
               for row in selections]
    if {item["input_tokens"] for item in records} != set(by_tier) or len(records) != 4:
        raise ValueError("Expected all four selected profiles, once each")
    print(json.dumps({
        "scope": (
            "Selected acceptance runs only. Launch settings establish enabled controls. "
            "Bounded SWA replay logs show execution in the service lifetime and are not per-profile "
            "formal attribution. QLI validation is from warmup. No donor's standalone TPS claim is made."
        ),
        "matrix_sha256": hash_file(args.matrix),
        "profiles": records,
    }, indent=2))


if __name__ == "__main__":
    main()
