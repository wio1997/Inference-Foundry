"""Bind the diagnostic capture to observed QLI V3 submits in the model ranks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


MARKER = re.compile(r"native QLI V3 submitted: ratio=([12]) rows=(\d+) "
                    r"index_dtype=torch\.int8 scale_dtype=torch\.float16 mode=([123]) candidate_block_size=8")
ENGINE = "a401cad22a868e2cb74a254b771487644f8ba435f54760beef63b40d14cd55ec"
DATA = "996f6296016c9736c87d4cd76c659a973fde0ac469fc3142ad4df9a291d63c2e"


def check(run):
    raw = (run / "decode-profile-capture.json").read_bytes()
    capture = json.loads(raw)
    assert capture["capture_succeeded"] and capture["engine_sha256"] == ENGINE and capture["dataset_sha256"] == DATA
    assert capture["start_http_status"] == capture["stop_http_status"] == 200
    assert len(capture["rank_argv_sha256"]) == len(capture["streams"]) == 16
    evidence = []
    for rank in range(16):
        log = (run / f"rank-{rank}.log").read_text(errors="replace")
        observed = [(int(ratio), int(rows), int(mode)) for ratio, rows, mode in MARKER.findall(log)]
        if not observed:
            raise ValueError(f"Rank {rank} did not record a native V3 submission")
        if "Python serving ACL graph replay: model=DeepseekV41ForCausalLM " not in log:
            raise ValueError(f"Rank {rank} did not report a V4.1 graph replay")
        evidence.append({"rank": rank, "submissions": observed})
    ratio_modes = {(ratio, mode) for row in evidence for ratio, _, mode in row["submissions"]}
    assert {ratio for ratio, _ in ratio_modes} == {1, 2}
    assert {1, 2} <= {mode for _, mode in ratio_modes}
    return {"capture_sha256": sha256(raw).hexdigest(), "engine_sha256": ENGINE, "dataset_sha256": DATA,
            "rows_format": ["compression_ratio", "query_rows", "candidate_mode"], "ranks": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(check(parser.parse_args().run), indent=2))
