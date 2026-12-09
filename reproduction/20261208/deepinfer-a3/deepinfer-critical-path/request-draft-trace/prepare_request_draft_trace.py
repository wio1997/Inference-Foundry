"""Attach a CPU-only observer before the pooled output handles are released."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

BASE = "a636d60ca5711f6b7c21e68370c3bd9c2de6fc3f4439a7429ca4f572f0edeebe"
INIT = "        self.request_output_pool = RequestOutputPool()\n"
OUT = "        return request_outputs, log_stats_func\n"
INIT_HOOK = """
        self._task18_request_draft_trace = None
        trace_path = os.environ.get("DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR")
        if trace_path:
            from deepinfer._C.engine import RequestOutput
            from task18_request_draft_trace import RequestDraftTrace

            self._task18_request_draft_trace = RequestDraftTrace(trace_path, RequestOutput)
"""
OUT_HOOK = """        if self._task18_request_draft_trace is not None:
            rank = dist.get_rank() if dist.is_initialized() else 0
            self._task18_request_draft_trace.observe(request_outputs, scheduler_outputs.scheduled_seqs, rank)
"""


def render(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("Expected the selected DeepInfer engine source")
    script = raw.decode()
    if script.count(INIT) != 1 or script.count(OUT) != 1:
        raise ValueError("Unexpected request-output lifetime")
    script = script.replace(INIT, INIT + INIT_HOOK).replace(OUT, OUT_HOOK + OUT)
    compile(script, output.name, "exec")
    with output.open("x") as stream:
        stream.write(script)
    return {"base_sha256": BASE, "probe_sha256": sha256(script.encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    print(json.dumps(render(**vars(parser.parse_args())), indent=2))
