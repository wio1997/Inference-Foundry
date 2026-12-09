"""Prepare the exact already-observed engine source for a targeted prefix trace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from task18_draft_prefix_trace import DraftPrefixTrace

SOURCE = "1a524aa1c871170085eecb1402afbe106e11ea93426bdc04007b4c9143c28136"
INIT = "        self._task18_request_draft_trace = None\n"
OUT = "        return request_outputs, log_stats_func\n"
INIT_HOOK = '''        self._task18_draft_prefix_trace = None
        prefix_trace_dir = os.environ.get("DEEPINFER_TASK18_PREFIX_TRACE_DIR")
        if prefix_trace_dir:
            from deepinfer._C.engine import RequestOutput
            from task18_draft_prefix_trace import DraftPrefixTrace

            self._task18_draft_prefix_trace = DraftPrefixTrace(
                prefix_trace_dir, os.environ["DEEPINFER_TASK18_PREFIX_TRACE_INPUT_SHA256"], RequestOutput)
'''
OUT_HOOK = '''        if self._task18_draft_prefix_trace is not None:
            rank = dist.get_rank() if dist.is_initialized() else 0
            self._task18_draft_prefix_trace.observe(request_outputs, scheduler_outputs, rank)
'''


def render(source, destination):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Expected the already-verified request-counter engine source")
    text = raw.decode()
    if text.count(INIT) != 1 or text.count(OUT) != 1:
        raise ValueError("The request-output lifetime changed")
    result = text.replace(INIT, INIT + INIT_HOOK).replace(OUT, OUT_HOOK + OUT)
    compile(result, destination.name, "exec")
    with destination.open("x") as stream:
        stream.write(result)
    return sha256(result.encode()).hexdigest()


class FakeOutput:
    def __init__(self, entries):
        self.entries = entries

    def get_request_id(self, ptr):
        return self.entries[ptr][0]

    def get_num_output_tokens(self, ptr):
        return self.entries[ptr][1]

    def get_token_id(self, ptr):
        return self.entries[ptr][2]

    def get_finished(self, ptr):
        return False

    def get_draft_tok(self, ptr):
        return 5 if ptr == 3 else 1

    def get_accept_tok(self, ptr):
        return 2 if ptr == 3 else 1


def fixture(work_dir):
    target = tuple(range(128))
    prompt_hash = sha256(struct.pack("<128i", *target)).hexdigest()
    seq = SimpleNamespace(request_id="target", get_prompt_len=lambda: 32768,
                          data=SimpleNamespace(get_token_ids=lambda: target))
    distractor = SimpleNamespace(request_id="other", get_prompt_len=lambda: 32768,
                                 data=SimpleNamespace(get_token_ids=lambda: tuple(range(1, 129))))
    tokens = [1000 + index for index in range(1, 33)]
    outputs = {index: ("target", index, token) for index, token in enumerate(tokens, 1)}
    outputs[100] = ("other", 1, 50)
    with TemporaryDirectory(prefix="draft-prefix-fixture.", dir=work_dir) as tmp:
        observer = DraftPrefixTrace(tmp, prompt_hash, FakeOutput(outputs))
        batch = SimpleNamespace(scheduled_seqs=[distractor, seq], prompt_run=True, num_batched_tokens=8192)
        observer.observe([100, 1], batch, 0)
        batch.prompt_run = False
        batch.num_batched_tokens = 10
        observer.observe([1, 2, 3], batch, 0)
        for number in range(4, 33):
            observer.observe([number], batch, 0)
        report = json.loads(observer.path.read_bytes())
        assert report["complete_prefix"] and len(report["positions"]) == 32
        assert report["positions"][0]["prompt_run"] and not report["positions"][1]["prompt_run"]
        assert report["positions"][2]["reported_draft_tokens_with_golden"] == 5
        for i, row in enumerate(report["positions"], 1):
            assert row["prefix_sha256"] == sha256(struct.pack(f"<{i}i", *tokens[:i])).hexdigest()
        assert report["positions"][1]["batch_tokens"] == 10


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--work-dir", type=Path, required=True)
    args = p.parse_args()
    fixture(args.work_dir.resolve(strict=True))
    print(json.dumps({"source_engine_sha256": SOURCE, "instrumented_engine_sha256": render(args.source, args.destination),
                      "scalar_token_fixture_passed": True}, indent=2))
