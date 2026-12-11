"""Render both corrected production options on the four pinned tier sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import fix_local_query_shadow_gate as gate
import stage_compact_prefill as compact
from stage_local_prefill_query import model_code as local_model


def digest(data):
    return sha256(data).hexdigest()


def audit(archive, local64, archive_model):
    profiles = json.loads(archive.read_bytes())["profiles"]
    assert [p["input_tokens"] for p in profiles] == [32768, 65536, 131072, 262144]
    native_backend = (local64 / compact.BACKEND).read_text()
    native_exchange = (local64 / compact.SHARD).read_text()
    assert digest(native_backend.encode()) == compact.PINS[compact.BACKEND]
    assert digest(native_exchange.encode()) == compact.PINS[compact.SHARD]
    compact_exchange = compact.shard_code(native_exchange)
    compile(compact_exchange, compact.SHARD.as_posix(), "exec")
    compact_backend = gate.render(compact.backend_code(native_backend), "compact")
    local_backend = gate.render(native_backend, "resident")
    results = []
    for profile in profiles:
        proof = profile["sources"]
        assert proof["backend"]["candidate_sha256"] == digest(native_backend.encode())
        assert proof["query_exchange"]["candidate_sha256"] == digest(native_exchange.encode())
        if profile["input_tokens"] == 65536:
            model = (local64 / compact.MODEL).read_text()
        else:
            original = archive_model.read_bytes()
            assert proof["model"]["sha256"] == digest(original)
            model = local_model(original.decode())
        assert proof["model"]["candidate_sha256"] == digest(model.encode())
        compact_model = compact.model_code(model)
        compile(compact_model, compact.MODEL.as_posix(), "exec")
        results.append({
            "input_tokens": profile["input_tokens"],
            "formal_reference_sha256": profile["accepted_sha256"],
            "formal_launch_sha256": profile["launch_sha256"],
            "single_8192_token_prefill_batches_observed": profile["observed_8192_token_single_request_batches"],
            "local_query_model_sha256": digest(model.encode()),
            "compact_model_sha256": digest(compact_model.encode()),
        })
    return {
        "scope": "CPU source preflight only, from two exact model variants and common backend/exchange. "
                 "The historic 8192-token batches indicate opportunity; they do not prove runtime path selection.",
        "historical_tier_binding_sha256": digest(archive.read_bytes()),
        "corrected_resident_backend_sha256": digest(local_backend.encode()),
        "corrected_compact_backend_sha256": digest(compact_backend.encode()),
        "compact_exchange_sha256": digest(compact_exchange.encode()),
        "profiles": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("local64", type=Path)
    parser.add_argument("archive_model", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
