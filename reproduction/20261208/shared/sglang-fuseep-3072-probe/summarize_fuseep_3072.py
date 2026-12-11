"""Reduce exact-count EP16 probe samples by the slowest device of each trial."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


CASES = ((2048, 16, "balanced"), (3072, 16, "balanced"),
         (3072, 8, "skew"), (3072, 4, "skew"))


def analyze(root):
    files = (root / "results") if (root / "results").is_dir() else root
    groups = []
    for case, (rows, senders, distribution) in enumerate(CASES):
        if not (root / f"case-{case}.exit").is_file():
            groups.append({"case":case,"state":"no terminal marker"})
            continue
        exit_code = int((root / f"case-{case}.exit").read_text())
        if exit_code:
            groups.append({"case":case,"state":"aborted","exit_code":exit_code})
            continue
        paths = [files / f"case-{case}-rank-{rank:02d}.json" for rank in range(16)]
        raw = [path.read_bytes() for path in paths]
        samples = [json.loads(payload) for payload in raw]
        assert [s["rank"] for s in samples] == list(range(16))
        assert all(s["rows"] == rows and s["active_senders"] == senders and s["distribution"] == distribution
                   and s["exact_expert_counts"] for s in samples)
        assert sum(s["received_routes"] for s in samples) == rows * senders * 6
        assert all(s["rank_has_inputs"] == (s["rank"] < senders) for s in samples)
        capacity = samples[0]["capacity_unsplit"]
        assert max(s["received_routes"] for s in samples) == capacity
        assert all(s["capacity_unsplit"] == capacity for s in samples)
        pins = {key: samples[0][key] for key in ("binding_sha256", "provider_sha256", "torch_npu")}
        assert all(s[key] == value for s in samples for key, value in pins.items())
        arms = list(samples[0]["arms"])
        assert all(list(s["arms"]) == arms for s in samples)
        timing = {}
        for metric in ("device_ms", "synchronized_host_ms"):
            results = {arm:[max(s["arms"][arm]["samples"][j][metric] for s in samples) for j in range(8)]
                       for arm in arms}
            estimates = {"max_rank_median_ms":{arm:median(trials) for arm,trials in results.items()}}
            if "split" in results:
                saved = [b - a for a,b in zip(results["unsplit"],results["split"])]
                estimates["paired_unsplit_saved_ms"] = median(saved)
                estimates["unsplit_faster_trials"] = sum(value > 0 for value in saved)
            timing[metric] = estimates
        result = {"case":case,"rows":rows,"active_senders":senders,"distribution":distribution,
                  "native_pins":pins,"actual_max_received":capacity,"split_capacities":samples[0]["capacity_by_split"],
                  "timing":timing,"torch_peak_increment_mib":{arm:max(s["arms"][arm]["torch_peak_increment_bytes"]
                      for s in samples) / 2**20 for arm in arms},
                  "rank_receipts_sha256":[sha256(payload).hexdigest() for payload in raw]}
        if "split" in arms:
            checks = [s["parity_unsplit_vs_split"] for s in samples]
            result["parity"] = {"ranks_with_equal_storage_bits":sum(row["storage_bits_equal"] for row in checks),
                                "different_values":sum(row["different_values"] for row in checks),
                                "max_abs":max(row["max_abs"] for row in checks)}
        groups.append(result)
    return {"scope":"Native provider on an EP16 device group, synthetic W8A8 tensors and fixed routes. "
                     "Exact receive capacity is precomputed for each call. Timings exclude route-histogram "
                     "sync and do not establish full-model performance.",
            "cases":groups}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(analyze(p.parse_args().root), indent=2, allow_nan=False))
