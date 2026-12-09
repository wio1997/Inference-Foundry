"""Independently validate the spare-node native Prefill/FuseEP pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def audit(job, tools):
    if (job / "pair.exit").read_text().strip() != "0":
        raise ValueError("The native Prefill comparison did not reach its terminal quality checks")
    proof = (job / "only-intended-change.json").read_bytes()
    changes = json.loads(proof)
    if set(changes["runtime_env_additions"]) != {
        "SGLANG_DSV41_ROUTED_MEGA_MOE=1", "SGLANG_DSV41_ROUTED_PREFILL_ONLY=1"
    } or changes["different_manifest_entries"] != [
        "external-inputs/2-sglang_mega_moe_routed.py", "launch-review.json", "launch.sh", "name"
    ]:
        raise ValueError("Unexpected runtime difference outside the Prefill route")
    stage = {arm:Path((job / f"{arm}.path").read_text().strip()).resolve(strict=True)
             for arm in ("control", "candidate")}
    query = run_path(str(tools / "audit_cold32_split_pair.py"))
    result = query["compare"](
        stage["control"], stage["candidate"],
        run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"],
        run_path(str(tools / "analyze_stream_timeline.py"))["load_times"],
        run_path(str(tools / "audit_common_stream_gaps.py"))["measure"],
        32768,
    )
    result.update(scope="The spare 910C same-host C32 Prefill-route comparison. The target anchor "
                        "is from the primary-host contract; no selection is made across hosts.",
                  normalized_launch_proof_sha256=sha256(proof).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
