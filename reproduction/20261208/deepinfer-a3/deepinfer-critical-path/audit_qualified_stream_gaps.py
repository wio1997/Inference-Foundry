"""Recompute stream gaps from both frameworks' accepted SQLite windows."""

import argparse
import ast
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
import sqlite3


PROFILES = (32768, 65536, 131072, 262144)


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def accepted_streams(root, phase, load_times):
    length = phase["input_tokens"]
    if (phase["valid_requests"], phase["output_tokens_per_request"],
            phase["peak_client_concurrency"], phase["steady_activity"]["observed_activity"]) != (32, 1024, 16, False):
        raise ValueError(f"Invalid formal receipt for {length}")
    sources = phase["source_sha256"]
    details_name, = (name for name in sources if name.endswith("_details.jsonl"))
    details = (root / details_name).resolve(strict=True)
    details.relative_to(root)
    if digest(details) != sources[details_name]:
        raise ValueError(f"Unexpected details digest for {length}")

    streams = []
    with ExitStack() as resources, details.open() as source:
        databases = {}
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row["success"], row["input_tokens"], row["output_tokens"]) != (True, length, 1024):
                raise ValueError(f"A request for {length} violates the workload")
            db = (details.parent / "db_data" / row["db_name"]).resolve(strict=True)
            if db not in databases:
                if digest(db) != sources[str(db.relative_to(root))]:
                    raise ValueError(f"Unexpected SQLite digest for {length}")
                connection = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
                databases[db] = resources.enter_context(closing(connection))
            reference = row["time_points"]
            if isinstance(reference, str):
                reference = ast.literal_eval(reference)
            times = load_times(databases[db], reference["__db_ref__"])
            streams.append(times)

    start = min(times[0] for times in streams)
    end = max(times[-1] for times in streams)
    if len(streams) != 32 or not math.isclose(end - start, phase["client_duration_s"], abs_tol=.001):
        raise ValueError(f"The SQLite timing for {length} differs from the accepted receipt")
    recorded_streams = phase["timestamps_s"]
    if len(recorded_streams) != len(streams):
        raise ValueError(f"The receipt for {length} has the wrong number of requests")
    for times, recorded in zip(streams, recorded_streams):
        for index, key in ((0, "start"), (1, "first_token"), (-1, "end")):
            if not math.isclose(times[index] - start, recorded[key], abs_tol=.001):
                raise ValueError(f"An individual request for {length} differs from the accepted receipt")
    return streams, sources[details_name]


def audit(args):
    load_times = run_path(str(args.reader))["load_times"]
    summarize = run_path(str(args.gap_auditor))["summarize"]
    receipts = {}
    records = []
    for label, root, receipt in (
        ("deepinfer", args.deepinfer_run, args.deepinfer_receipt),
        ("vllm", args.vllm_run, args.vllm_receipt),
    ):
        receipts[label] = digest(receipt)
        report = json.loads(receipt.read_bytes())
        if report["engine"] != label:
            raise ValueError(f"Expected the {label} receipt")
        for length in PROFILES:
            phase, = (p for p in report["phases"] if p["phase"] == "formal" and p["input_tokens"] == length)
            streams, source = accepted_streams(root.resolve(strict=True), phase, load_times)
            records.append({"engine": label, "input_tokens": length, "details_sha256": source, **summarize(streams)})
    return {
        "scope": "C16 cold 32K–256K, 32 retained 1024-token streams per engine and length on one Ascend 910C host.",
        "boundary": "Positive client frame intervals classified by outstanding first token and live streams at the midpoint. Intervals can span multiple tokens or include delivery delay. Long-gap elapsed time is counted once.",
        "input_receipt_sha256": receipts,
        "reader_sha256": digest(args.reader),
        "gap_auditor_sha256": digest(args.gap_auditor),
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deepinfer_run", "deepinfer_receipt", "vllm_run", "vllm_receipt", "reader", "gap_auditor"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(parser.parse_args()), indent=2))
