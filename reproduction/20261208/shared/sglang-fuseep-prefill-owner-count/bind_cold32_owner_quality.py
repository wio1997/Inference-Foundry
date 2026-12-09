"""Bind the verified fixed answers and new owner-count kernel objects to the formal receipt."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

FIXED = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("formal", type=Path)
    parser.add_argument("fixed_answer", type=Path)
    parser.add_argument("triton_cache", type=Path)
    args = parser.parse_args()
    raw = args.fixed_answer.read_bytes()
    if sha256(raw).hexdigest() != FIXED:
        raise ValueError("Fixed responses differ from the qualified baseline")
    answers = json.loads(raw)
    cases, positive = answers["cases"], answers["short_controls"]
    if len(cases) != 16 or len(positive) != 2 or not all(x["exact_rendered_answer"] for x in cases + positive):
        raise ValueError("Fixed answer checks did not pass")
    report = json.loads(args.formal.read_text())
    for name, count in (("warmup", 16), ("formal", 32)):
        p, = (row for row in report["phases"] if row["input_tokens"] == 32768 and row["phase"] == name)
        if (p["valid_requests"], p["peak_client_concurrency"], p["output_tokens_per_request"]) != (count, 16, 1024):
            raise ValueError(f"The {name} shape differs from the cold32K contract")
        if p["steady_activity"]["observed_activity"]:
            raise ValueError(f"The selected {name} had compilation activity")
    kernels = {name: [] for name in ("_partial_counts.npubin", "_combine.npubin")}
    for name in kernels:
        for path in sorted(args.triton_cache.rglob(name)):
            kernels[name].append(sha256(path.read_bytes()).hexdigest())
        if not kernels[name]:
            raise ValueError(f"The service did not leave a witness for {name}")
    report["fixed_answer_quality"] = [{"input_tokens": 32768, "fixed_answer_exact": len(cases),
                                       "short_positive_controls_exact": len(positive), "receipt_sha256": FIXED}]
    report["owner_count_device_binary_sha256"] = kernels
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
