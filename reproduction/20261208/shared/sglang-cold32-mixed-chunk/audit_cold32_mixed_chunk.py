"""Compare the mixed-chunk run against the qualified DP4 control."""

import argparse
import json
from pathlib import Path
from runpy import run_path


def audit(control, job, tools):
    treatment = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    treatment.relative_to(job.resolve(strict=True))
    launch = json.loads((job / "mixed-launch-review.json").read_bytes())
    assert launch["only_serving_arg_added"] == "--enable-mixed-chunk"
    log = treatment / "runtime/baseline/sglang/server.log"
    with log.open() as stream:
        assert any("'enable_mixed_chunk': True" in line for line in stream if "server_args=" in line)
    def tool(name, function):
        return run_path(str(tools / name))[function]

    result = tool("audit_cold32_split_pair.py", "compare")(
        control, treatment,
        tool("audit_cann93_cold32_stream_tail.py", "formal"),
        tool("analyze_stream_timeline.py", "load_times"),
        tool("audit_common_stream_gaps.py", "measure"),
    )
    result["scope"] = "Same-host cold 32K, frozen C16 prompts, 1024 output, four proposals. The only serving CLI difference is mixed chunking."
    result["launch"] = launch
    result["effective_mixed_chunk_enabled"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "job", "tools"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
