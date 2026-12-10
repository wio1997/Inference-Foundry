"""Verify the draft-kernel files from excluded V0.34 cold-32K formal windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


LAUNCH = "320c04d30b7f558c94b6b614d2e21c9914a648406c6e51ac78499b36b538c612"


def verify(arm, failed_run):
    root = (arm / "foundry-runs/spec4/runtime").resolve(strict=True)
    launch = sha256((arm / "launch-four-proposals.sh").read_bytes()).hexdigest()
    if launch != LAUNCH:
        raise ValueError("The current arm is not the observed four-tier launcher")
    cache = {}
    attempts = []
    for attempt in (1, 2):
        window = failed_run / f"compile_flagged_attempts/formal_32768_try{attempt}"
        proof_raw = (window / "32768_formal_steady_activity.json").read_bytes()
        proof = json.loads(proof_raw)
        if (not proof["observed_activity"] or len(proof["new_files"]) != 8
                or proof["removed_files"] or proof["modified_files"]):
            raise ValueError(f"Unexpected observed activity in window {attempt}")
        for file in proof["new_files"]:
            path = (root / file).resolve(strict=True)
            path.relative_to(root)
            if not path.is_file() or not path.stat().st_size or "_prepare_dflash_inputs_kernel" not in path.name:
                raise ValueError(f"Missing expected draft kernel artifact in window {attempt}")
            cache[file] = sha256(path.read_bytes()).hexdigest()
        raw = json.loads((window / "raw_validation.json").read_bytes())
        if (raw["successful"], raw["input_tokens"], raw["output_tokens"], raw["max_concurrency"]) != (32, 32768, 1024, 16):
            raise ValueError(f"Unexpected frozen benchmark shape in window {attempt}")
        attempts.append({"attempt": attempt, "steady_activity_sha256": sha256(proof_raw).hexdigest(),
                         "diagnostic_output_tps": raw["output_tokens_per_s"], "eligible": False})
    assert len(cache) == 16 and sum(name.endswith(".npubin") for name in cache) == 2
    return {"launch_sha256": launch, "excluded_formal_windows": attempts,
            "verified_cache_objects_sha256": dict(sorted(cache.items())),
            "terminal_status": "reuse_verified_compilation_cache_with_same_engine_and_launch"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    parser.add_argument("failed_run", type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
