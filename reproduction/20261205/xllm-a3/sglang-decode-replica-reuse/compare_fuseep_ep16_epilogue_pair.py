"""Check all EP16 outputs and compare the per-replay slowest rank."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def compare(stage):
    fixture = (stage / "fixture.json").read_bytes()
    fixture_sha = hashlib.sha256(fixture).hexdigest()
    cases_expected = {
        (case["ordinal"], case["layer"]): case["global_dp_rows"]
        for case in json.loads(fixture)["cases"]
    }
    if not cases_expected:
        raise ValueError("The frozen EP16 replay has no route cases")
    baseline = {}
    arms = []
    for index, split in enumerate((22, 5, 5, 22)):
        arm = stage / f"arm-{index}-split-{split}"
        if (arm / "device.exit").read_text().strip() != "0":
            raise ValueError(f"Arm {index} failed device execution")
        ranks = [json.loads((arm / f"rank-{rank:02d}.json").read_bytes()) for rank in range(16)]
        for rank, result in enumerate(ranks):
            if (result["rank"], result["world_size"]) != (rank, 16):
                raise ValueError("Unexpected device rank")
            if result["route_fixture_sha256"] != fixture_sha:
                raise ValueError("Arms used different route fixtures")
            for sample in result["cases"]:
                ident = f'replay-{sample["ordinal"]}-layer-{sample["layer"]}'
                raw = (arm / f"rank-{rank:02d}-{ident}.bf16").read_bytes()
                if len(raw) != sample["sender_rows"] * 5120 * 2:
                    raise ValueError("Raw output size disagrees with the measured shape")
                if hashlib.sha256(raw).hexdigest() != sample["output_sha256"]:
                    raise ValueError("Raw output digest disagrees with the receipt")
        if len({result["provider_sha256"] for result in ranks}) != 1:
            raise ValueError("Ranks loaded different provider libraries")
        expected_order = list(cases_expected)
        if any([(sample["ordinal"], sample["layer"]) for sample in result["cases"]] != expected_order
               for result in ranks):
            raise ValueError("Route cases differ from the frozen fixture")

        summaries = []
        for results in zip(*(result["cases"] for result in ranks)):
            case = (results[0]["ordinal"], results[0]["layer"])
            if any((sample["ordinal"], sample["layer"]) != case for sample in results):
                raise ValueError("Ranks returned different cases")
            checks = [(sample["output_sha256"], sample["recv_counts"]) for sample in results]
            if baseline.setdefault(case, checks) != checks:
                raise ValueError(f"Output or expert count changed in arm {index}, case {case}")
            if {len(sample["replay_ms"]) for sample in results} != {16}:
                raise ValueError("Incomplete graph timing sample")
            spans = [max(samples) for samples in zip(*(sample["replay_ms"] for sample in results))]
            if min(spans) <= 0:
                raise ValueError("Invalid graph timing sample")
            summaries.append({"ordinal": case[0], "layer": case[1], "max_rank_median_ms": median(spans),
                              "max_rank_samples_ms": spans})
        arms.append({"index": index, "split": split, "cases": summaries})
    comparisons = []
    if len(baseline) != len(cases_expected):
        raise ValueError("Route case identities are incomplete or repeated")
    for cases in zip(*(arm["cases"] for arm in arms)):
        control = [cases[i]["max_rank_median_ms"] for i in (0, 3)]
        candidate = [cases[i]["max_rank_median_ms"] for i in (1, 2)]
        ordinal, layer = cases[0]["ordinal"], cases[0]["layer"]
        comparisons.append({"ordinal": ordinal, "layer": layer,
                            "global_dp_rows": cases_expected[ordinal, layer],
                            "control_medians_ms": control, "candidate_medians_ms": candidate,
                            "adjacent_pair_change_percent": [100 * (after / before - 1)
                                                             for before, after in zip(control, candidate)],
                            "change_percent": 100 * (median(candidate) / median(control) - 1)})
    return {"route_fixture_sha256": fixture_sha, "outputs_and_counts_bitwise_equal": True,
            "scope": "Real route IDs and masks with synthetic weights, hidden states and probabilities. "
                     "Only fused operator graph time on the tested EP16 host.",
            "arms": arms, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.stage), indent=2))
