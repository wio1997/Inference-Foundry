"""Project INT8 index capacity from the exact model layout and measured cache cap."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def load(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(config, observed_capacity, rank_zero_log, engine_sha):
    model = load(config)
    model = model.get("text_config", model)
    observed = load(observed_capacity)
    capacity = observed["minimum_compressed_token_capacity"]
    budget = observed["kv_budget_bytes"]
    tuning = re.compile(r"target_constant_bytes=(\d+), draft_constant_bytes=(\d+), target_common_unit_bytes=(\d+), "
                        r"draft_common_unit_bytes=(\d+), common_blocks_per_unit=(\d+)")
    raw_log = rank_zero_log.read_bytes()
    observations = {tuple(map(int, groups)) for groups in tuning.findall(raw_log.decode(errors="replace"))}
    target, draft, old_unit, draft_unit, pages_per_unit = observations.pop()
    if observations or draft_unit != 0 or pages_per_unit != 2:
        raise ValueError("Expected one consistent three-layer SWA draft and a two-page target unit")
    dtype_bytes, index_bytes, scale_bytes = 2, 1, 2
    block = 128
    head, index_head = model["head_dim"], model["index_head_dim"]
    ratios = [model["compress_ratios"][layer] for layer in model["kv_source_layer_ids"]]
    c1, c2 = ratios.count(1), ratios.count(2)
    layers_per_unit = pages_per_unit * c1 + pages_per_unit // 2 * c2
    expected_old_unit = layers_per_unit * block * (head + index_head) * dtype_bytes
    new_unit = layers_per_unit * block * (head * dtype_bytes + index_head * index_bytes + scale_bytes)
    assert expected_old_unit == old_unit, "Observed unit cost does not match real model geometry"
    cases = {}
    for policy, fixed in (("target_only", target), ("target_and_draft", target + draft)):
        capacities = {key: (budget - fixed) // unit * pages_per_unit * block
                      for key, unit in (("auto", old_unit), ("int8", new_unit))}
        cases[policy] = {"fixed_bytes": fixed, "tokens": capacities,
                         "matches_observed_auto_capacity": capacities["auto"] == capacity,
                         "int8_margin_over_256k_floor": capacities["int8"] - observed["five_long_requests_token_floor"]}
    if sum(policy["matches_observed_auto_capacity"] for policy in cases.values()) != 1:
        raise ValueError("The measured auto capacity does not distinguish the fixed-cost policies")
    return {"scope": "Ascend 910C V4.1 Flash 1017 W8A8, projection using the measured rank-0 cache contract. "
                     "The INT8 allocation and throughput still require model validation on device.",
            "measured_engine_sha256": engine_sha, "model_control_sha256": checksum(config),
            "measured_capacity_receipt_sha256": checksum(observed_capacity),
            "rank_zero_log_sha256": hashlib.sha256(raw_log).hexdigest(), "budget_bytes": budget,
            "observed_auto_compressed_tokens_per_rank": capacity,
            "five_long_requests_token_floor": observed["five_long_requests_token_floor"],
            "head_dim": head, "index_head_dim": index_head, "c1_source_layers": c1, "c2_source_layers": c2,
            "auto_bytes_per_common_unit": old_unit, "int8_bytes_per_common_unit": new_unit,
            "projected_capacity_policies": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "observed_capacity", "rank_zero_log"):
        cli.add_argument(name, type=Path)
    cli.add_argument("engine_sha256")
    args = cli.parse_args()
    print(json.dumps(project(args.config, args.observed_capacity, args.rank_zero_log, args.engine_sha256), indent=2))
