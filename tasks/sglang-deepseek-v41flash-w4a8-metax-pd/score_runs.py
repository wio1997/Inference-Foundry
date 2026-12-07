"""Compare two frozen 2P1D runs using the raw successful streaming request records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import re
import tarfile

FORMAL_LENGTHS = (32768, 65536, 131072, 262144)
ACTIVE_CONTRACT = Path(__file__).with_name("benchmark-contract.json")
if not ACTIVE_CONTRACT.is_file():
    ACTIVE_CONTRACT = (Path(__file__).resolve().parent.parent / "inference-foundry" / "tasks" /
                       "sglang-deepseek-v41flash-w4a8-metax-pd" / "benchmark-contract.json")
COMPARABLE_MANIFEST_FIELDS = (
    "model", "api", "kv_transport", "requested_lengths", "count_per_length", "concurrency",
    "score", "one_unmeasured_distinct_prompt_each_length", "seed",
)


def match_member(archive, suffix):
    members = [member for member in archive.getmembers()
               if member.isfile() and member.name.endswith("/" + suffix.lstrip("/"))]
    if len(members) != 1:
        raise ValueError(f"Expected one {suffix} in {archive.name}, got {len(members)}")
    return members[0]


def json_member(archive, suffix, lines=False):
    with archive.extractfile(match_member(archive, suffix)) as stream:
        if lines:
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)


def counter(archive, suffix, name, labels):
    with archive.extractfile(match_member(archive, suffix)) as stream:
        payload = stream.read().decode()
    if not payload or payload.startswith("unavailable:"):
        raise ValueError(f"Worker metrics unavailable for {suffix}")
    prefix = name + "{"
    values = []
    for line in payload.splitlines():
        if not line.startswith(prefix):
            continue
        sample, value = line.split("}", 1)
        parsed = dict(re.findall(r'([A-Za-z_0-9]+)="([^"]*)"', sample))
        if all(parsed.get(k) == v for k, v in labels.items()):
            values.append(float(value.strip()))
    if len(values) > 1:
        raise ValueError(f"Multiple samples match {name} at {suffix}")
    return values[0] if values else 0.0


def counter_delta(archive, length, role, name, labels):
    stem = f"/input-{length}/{role}-metrics-"
    before = counter(archive, stem + "before.txt", name, labels)
    after = counter(archive, stem + "after.txt", name, labels)
    if after < before:
        raise ValueError(f"{name} reset on {role} in {length} run")
    return after - before


def observed_route_counts(archive, length):
    prefill = {}
    for role in ("P1", "P2"):
        streaming = counter_delta(
            archive, length, role, "sglang:num_requests_total",
            {"engine_type": "prefill", "is_streaming": "true"},
        )
        transfers = counter_delta(
            archive, length, role, "sglang:kv_transfer_latency_ms_count",
            {"engine_type": "prefill", "tp_rank": "0"},
        )
        prefill[role] = {"streamed_requests": streaming, "kv_transfers": transfers}
    decode = counter_delta(
        archive, length, "D", "sglang:num_requests_total",
        {"engine_type": "decode", "is_streaming": "true"},
    )
    return {"prefill": prefill, "decode_streamed_requests": decode}


def route_evidence(archive, length, expected):
    counts = observed_route_counts(archive, length)
    prefill = counts["prefill"]
    decode = counts["decode_streamed_requests"]
    if decode != expected or sum(row["streamed_requests"] for row in prefill.values()) != expected:
        raise ValueError(f"Request counts disagree with the measurement cohort at {length}")
    for role, row in prefill.items():
        if row["kv_transfers"] < row["streamed_requests"]:
            raise ValueError(f"{role} has insufficient KV transfer evidence at {length}")
    return counts


def assert_worker_configuration_receipts(archive, manifest):
    receipts = manifest.get("worker_configuration_receipts", {})
    for receipt in receipts.values():
        if "file" in receipt:
            with archive.extractfile(match_member(archive, receipt["file"])) as stream:
                source = stream.read()
            if sha256(source).hexdigest() != receipt["sha256"]:
                raise ValueError(f"Worker configuration receipt does not match its hash in {archive.name}")


def load_receipts(path):
    with tarfile.open(path, "r:*") as archive:
        manifest = json_member(archive, "manifest.json")
        if not manifest.get("kv_transport"):
            raise ValueError(f"{path.name} does not identify the KV transport")
        if manifest.get("formal_contract") is True:
            assert_worker_configuration_receipts(archive, manifest)
        measurements = {}
        for length in FORMAL_LENGTHS:
            if length not in manifest["requested_lengths"]:
                raise ValueError(f"{path.name} did not request length {length}")
            rows = json_member(archive, f"input-{length}/requests.jsonl", lines=True)
            metrics = json_member(archive, f"/input-{length}/summary.json")
            output_tokens = manifest.get("required_output_tokens", metrics["output_tokens"])
            if output_tokens != metrics["output_tokens"] or output_tokens <= 0:
                raise ValueError(f"{path.name} has inconsistent output length at {length}")
            if len(rows) != manifest["count_per_length"]:
                raise ValueError(f"{path.name} {length} has an unexpected request count")
            for row in rows:
                valid = (
                    row["valid"] is True and row["received_done"] is True and row["finish_reason"]
                    and row["requested_input"] == length and row["usage"]["prompt_tokens"] == length
                    and row["requested_output"] == output_tokens and row["usage"]["completion_tokens"] == output_tokens
                    and row["ended_monotonic"] > row["started_monotonic"]
                )
                if not valid:
                    raise ValueError(f"{path.name} {length} contains an ineligible request")
            identifiers = {row["request_id"]: row["prompt_sha256"] for row in rows}
            if len(identifiers) != len(rows):
                raise ValueError(f"{path.name} {length} repeats a request identifier")
            first_send = min(row["started_monotonic"] for row in rows)
            last_complete = max(row["ended_monotonic"] for row in rows)
            throughput = (output_tokens * len(rows)) / (last_complete - first_send)
            if any(not isinstance(row.get("output_ids"), list) or len(row["output_ids"]) != output_tokens for row in rows):
                raise ValueError(f"{path.name} {length} does not preserve all output token IDs")
            outputs = {row["request_id"]: (row["output_ids"], row["finish_reason"]) for row in rows}
            routes = route_evidence(archive, length, len(rows))
            if manifest.get("formal_contract") is True:
                expected = manifest["required_formal_concurrency"]
                if manifest["concurrency"] != expected or metrics.get("peak_in_flight") != expected:
                    raise ValueError(f"{path.name} did not reach its formal concurrency at length {length}")
                if any(route["streamed_requests"] == 0 for route in routes["prefill"].values()):
                    raise ValueError(f"{path.name} did not test both Prefill workers at length {length}")
            measurements[length] = {"prompts": identifiers, "outputs": outputs, "output_tokens": output_tokens,
                                    "output_tps": throughput,
                                    "routes": routes, "metrics": metrics}
        for role in ("P1", "P2"):
            if not any(row["routes"]["prefill"][role]["streamed_requests"] > 0
                       for row in measurements.values()):
                raise ValueError(f"No measured requests used {role} in {path.name}")
    return manifest, measurements


def load_fixed_route_oracle(directory, contract):
    target_input = max(contract["formal_input_tokens"])
    target_output = contract["required_output_tokens"]
    references = {}
    receipt_hashes = {}
    for role, suffix in (("P1", "32"), ("P2", "33")):
        path = directory / f"prefill-{suffix}.jsonl"
        source = path.read_bytes()
        rows = [json.loads(line) for line in source.splitlines() if line.strip()]
        if len(rows) != 2 or {row["repetition"] for row in rows} != {1, 2}:
            raise ValueError(f"Expected two fixed-route oracle repetitions for {role} in {directory}")
        signatures = []
        for row in rows:
            if (not row["valid"] or row["rank"] != 0 or row["actual_rank"] != 0 or
                    row["prompt_tokens"] != target_input or len(row["output_ids"] or []) != target_output or
                    not row.get("prompt_sha256") or not row.get("finish_reason")):
                raise ValueError(f"Invalid fixed-route oracle receipt for {role} in {directory}")
            signatures.append((row["prompt_sha256"], row["output_ids"], row["finish_reason"]))
        if signatures[0] != signatures[1]:
            raise ValueError(f"The fixed-route oracle does not repeat on {role} in {directory}")
        references[role] = signatures[0]
        receipt_hashes[role] = sha256(source).hexdigest()
    if references["P1"][0] != references["P2"][0]:
        raise ValueError(f"The fixed-route oracle inputs differ between Prefill workers in {directory}")
    return references, receipt_hashes


def compare(reference, candidate, *, reference_oracle=None, candidate_oracle=None):
    reference_manifest, reference_rows = reference
    candidate_manifest, candidate_rows = candidate
    for field in COMPARABLE_MANIFEST_FIELDS:
        if reference_manifest[field] != candidate_manifest[field]:
            raise ValueError(f"The two runs disagree on {field}")
    contract_source = ACTIVE_CONTRACT.read_bytes()
    contract = json.loads(contract_source)
    oracle_receipts = None
    if reference_oracle is not None and candidate_oracle is not None:
        reference_outputs, reference_hashes = load_fixed_route_oracle(reference_oracle, contract)
        candidate_outputs, candidate_hashes = load_fixed_route_oracle(candidate_oracle, contract)
        for role in reference_outputs:
            if reference_outputs[role] != candidate_outputs[role]:
                raise ValueError(f"The candidate changes the fixed-route oracle output for {role}")
        oracle_receipts = {"baseline": reference_hashes, "candidate": candidate_hashes}
    result = []
    for length in FORMAL_LENGTHS:
        if reference_rows[length]["output_tokens"] != candidate_rows[length]["output_tokens"]:
            raise ValueError(f"The two runs used different output lengths at length {length}")
        if reference_rows[length]["prompts"] != candidate_rows[length]["prompts"]:
            raise ValueError(f"The two runs used different prompts at length {length}")
        outputs_a = reference_rows[length]["outputs"]
        outputs_b = candidate_rows[length]["outputs"]
        stream_matches = sum(output == outputs_b[request_id] for request_id, output in outputs_a.items())
        if oracle_receipts is None and stream_matches != len(outputs_a):
            raise ValueError(f"Generated token IDs or termination changed at length {length}")
        baseline = reference_rows[length]["output_tps"]
        trial = candidate_rows[length]["output_tps"]
        result.append({"input_tokens": length, "baseline_tps": baseline, "candidate_tps": trial,
                       "stream_outputs_matched": stream_matches, "stream_outputs_compared": len(outputs_a),
                       "ratio": trial / baseline})
    average = statistics.mean(row["ratio"] for row in result)
    contract_digest = sha256(contract_source).hexdigest()
    formal_eligible = oracle_receipts is not None and all(
        manifest.get("formal_contract") is True and
        manifest["concurrency"] == manifest.get("required_formal_concurrency") == contract["benchmark"]["concurrency"] and
        manifest.get("required_output_tokens") == contract["required_output_tokens"] and
        manifest.get("benchmark_contract_sha256") == contract_digest
        for manifest in (reference_manifest, candidate_manifest)
    )
    if formal_eligible:
        for field in ("benchmark_contract_sha256", "measurement_client_sha256"):
            if not reference_manifest.get(field) or reference_manifest[field] != candidate_manifest.get(field):
                raise ValueError(f"Formal runs need matching {field}")
        if reference_manifest.get("gateway_health_check_timeout_secs") != candidate_manifest.get("gateway_health_check_timeout_secs"):
            raise ValueError("Formal framework comparison requires the same gateway health-check timeout")
    return {"rows": result, "mean_throughput_ratio": average, "target": 1.5,
            "fixed_route_oracle_receipts": oracle_receipts,
            "formal_eligible": formal_eligible, "hits_throughput_target": formal_eligible and average >= 1.5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_archive", type=Path)
    parser.add_argument("candidate_archive", nargs="?", type=Path)
    parser.add_argument("--baseline-oracle", type=Path)
    parser.add_argument("--candidate-oracle", type=Path)
    args = parser.parse_args()
    if (args.baseline_oracle is None) != (args.candidate_oracle is None):
        parser.error("Provide both fixed-route oracle directories for a formal comparison")
    if args.baseline_oracle is not None and args.candidate_archive is None:
        parser.error("Fixed-route oracle comparison requires a candidate archive")
    reference = load_receipts(args.baseline_archive)
    if args.candidate_archive is None:
        manifest, measurements = reference
        result = {
            "manifest": manifest,
            "rows": {length: {"output_tps": row["output_tps"], "routes": row["routes"],
                               "metrics": row["metrics"]} for length, row in measurements.items()},
        }
    else:
        result = compare(reference, load_receipts(args.candidate_archive),
                         reference_oracle=args.baseline_oracle, candidate_oracle=args.candidate_oracle)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
