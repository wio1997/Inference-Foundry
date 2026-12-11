"""Locate the cold-64K client phase gap to the selected main-host vLLM reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_sglang_cold64_compact_tail import client_intervals


def arm(path, provenance, measured):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    assert any(item["file"] == path.name and item["sha256"] == digest for item in provenance)
    doc = json.loads(raw)
    phase, = (row for row in doc["phases"] if row["input_tokens"] == 65536 and row["phase"] == "formal")
    assert (phase["valid_requests"], phase["peak_client_concurrency"], phase["output_tokens_per_request"]) == (32, 16, 1024)
    assert not phase["steady_activity"]["observed_activity"]
    rows = [(x["start"], x["first_token"], x["end"]) for x in phase["timestamps_s"]]
    assert len(rows) == 32 and all(a <= b <= c for a, b, c in rows)
    origin = min(row[0] for row in rows)
    refill = sorted(row[0] for row in rows)[16]
    wall = max(row[-1] for row in rows) - origin
    assert abs(wall - measured["client_wall_s"]) < .001
    assert abs(32 * 1024 / wall - measured["output_tps"]) < .001
    return {"receipt_sha256": digest, "wall_s": wall, "tps": measured["output_tps"],
            "first_refill_s": refill - origin, "client_intervals_s": client_intervals(dict(enumerate(rows)), refill)}


def audit(matrix, deepinfer, vllm):
    source = matrix.read_bytes()
    config = json.loads(source)
    assert config["vllm_reference_version"]["image_tag"] == "v0.34.0rc1-a3"
    profile, = (row for row in config["profiles"] if row["input_tokens"] == 65536)
    a, b = (arm(path, config["provenance"][role], profile["measured"][role])
            for role, path in (("deepinfer", deepinfer), ("vllm", vllm)))
    delta = {part: {key: a["client_intervals_s"][part][key] - value for key, value in timings.items()}
             for part, timings in b["client_intervals_s"].items()}
    return {"scope": "Selected main-host cold-64K client occupancy. These phases describe waiting and streaming, not operator durations.",
            "matrix_sha256": sha256(source).hexdigest(), "deepinfer": a, "vllm_034_a3": b,
            "client_phase_delta_s": delta, "wall_gap_s": a["wall_s"] - b["wall_s"],
            "first_refill_gap_s": a["first_refill_s"] - b["first_refill_s"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "deepinfer", "vllm"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
