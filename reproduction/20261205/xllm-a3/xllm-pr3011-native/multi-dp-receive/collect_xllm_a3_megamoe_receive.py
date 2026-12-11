"""Verify all 16 rank receipts and native scratch sizes for the receive bound probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


QUERY = re.compile(
    r"TASK18_CANN_MEGAMOE_WORKSPACE event=query bytes=(?P<bytes>\d+) rows=(?P<rows>\d+) "
    r"hidden=(?P<hidden>\d+) topk=(?P<topk>\d+) ep=(?P<ep>\d+) experts=(?P<experts>\d+) "
    r"cap=(?P<cap>\d+) max_recv=(?P<max_recv>\d+) ccl_bytes=(?P<ccl_bytes>\d+) quant=(?P<quant>\d+)"
)
CASES = ("balanced", "one-owner")
SHAPE = {"rows": 1024, "hidden": 5120, "topk": 6, "ep": 16, "experts": 384, "cap": 1024, "quant": 2}


def collect(stage, senders=(4,)):
    assert (stage / "controller.exit").read_text().strip() == "0"
    cases = [(active, case) for active in senders for case in CASES]
    reports = {f"senders_{active}_{case}": [] for active, case in cases}
    bindings = json.loads((stage / "provider-binding.json").read_text())
    for rank in range(SHAPE["ep"]):
        rank_root = stage / "torchrun"
        trace, = rank_root.glob(f"*/attempt_0/{rank}/stderr.log")
        stderr = trace.read_text(errors="replace")
        assert "event=allocation_error" not in stderr, rank
        queries = [{key: int(value) for key, value in match.groupdict().items()}
                   for match in QUERY.finditer(stderr)]
        assert len(queries) == 2 * len(cases), (rank, len(queries))
        receipt = (stage / f"rank-{rank:02d}.json").read_bytes()
        reports_for_rank = json.loads(receipt)
        assert [(report.get("active_senders", 4), report["case"]) for report in reports_for_rank] == cases
        for case_index, report in enumerate(reports_for_rank):
            active, case = cases[case_index]
            bound = active * SHAPE["rows"] * SHAPE["topk"]
            auto, explicit = queries[2 * case_index : 2 * case_index + 2]
            assert report["rank"] == rank and report["active_outputs_bitwise_equal"]
            assert report["physical_rows"] == SHAPE["rows"]
            assert report["active_rows"] == (SHAPE["rows"] if rank < active else 0)
            assert report["received_rows"] == sum(report["expert_counts"])
            assert len(report["expert_counts"]) == SHAPE["experts"] // SHAPE["ep"]
            assert all(query[key] == value for query in (auto, explicit) for key, value in SHAPE.items())
            assert auto["max_recv"] == 0 and explicit["max_recv"] == report["explicit_receive_limit"] == bound
            assert auto["ccl_bytes"] == explicit["ccl_bytes"] == report["ccl_bytes"]
            reports[f"senders_{active}_{case}"].append({
                **report, "workspace_bytes_auto": auto["bytes"], "workspace_bytes_explicit": explicit["bytes"],
                "rank_receipt_sha256": sha256(receipt).hexdigest(),
            })
    for active, case in cases:
        ranks = reports[f"senders_{active}_{case}"]
        bound = active * SHAPE["rows"] * SHAPE["topk"]
        assert sum(row["received_rows"] for row in ranks) == bound, case
        if case == "one-owner":
            assert ranks[0]["received_rows"] == bound
    return {"shape": SHAPE, "active_senders": list(senders), "source_overrides_sha256": bindings,
            "synthetic_operator_evidence": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--senders", type=int, nargs="+", choices=(4, 8, 12), default=[4])
    args = parser.parse_args()
    assert args.senders == sorted(set(args.senders))
    print(json.dumps(collect(args.stage, args.senders), indent=2))
