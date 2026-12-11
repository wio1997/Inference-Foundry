"""Attribute the FP32 formal tail against the two exact cold 64K controls."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from audit_cold64_scoped_sparse_tail import purely_streaming


def audit(job, scoped, selected, tools):
    candidate = Path((job / "candidate.path").read_text().strip())
    comparison = json.loads((job / "formal-audit.json").read_bytes())
    read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))["accepted"]
    windows = {}
    for name, stage in (("scoped", scoped), ("candidate", candidate), ("selected", selected)):
        streams, digest = read(accepted(stage), load_times, 65536)
        source = comparison["against_current_selected" if name == "selected" else "against_scoped_control"]
        role = "candidate" if name == "candidate" else "control"
        assert digest == source[f"{role}_accepted_sha256"] and len(streams) == 32
        origin = min(sample[0] for sample in streams.values())
        endpoints = {key: (s[0]-origin, s[1]-origin, s[-1]-origin) for key, s in streams.items()}
        pure = purely_streaming(endpoints)
        assert abs(sum(pure.values()) - source["client_phases_seconds"][role]["streaming_only"]) < 0.001
        windows[name] = (endpoints, pure, digest)
    assert windows["scoped"][0].keys() == windows["candidate"][0].keys() == windows["selected"][0].keys()
    scoped_last = max(windows["scoped"][0], key=lambda key: windows["scoped"][0][key][-1])

    def span(row):
        return {"ttft_s": row[1]-row[0], "post_first_s": row[2]-row[1], "last_offset_s": row[2]}

    out = {}
    for name, (endpoints, pure, digest) in windows.items():
        tail = max(endpoints, key=lambda key: endpoints[key][-1])
        out[name] = {
            "accepted_sha256": digest,
            "one_stream_pure_s": pure.get(1, 0.0),
            "ending_request_sha256": tail,
            "ending_request": span(endpoints[tail]),
            "scoped_ending_request": span(endpoints[scoped_last]),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "scoped", "selected", "tools"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.job, args.scoped, args.selected, args.tools), indent=2, allow_nan=False))
