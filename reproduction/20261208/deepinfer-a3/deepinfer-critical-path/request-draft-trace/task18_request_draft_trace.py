"""Diagnostic-only per-request counters already present in CPU RequestOutput."""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import time


class RequestDraftTrace:
    def __init__(self, directory, output):
        self.output = output
        self.path = Path(directory) / f"request-drafts-{os.getpid()}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)
        self.live = {}

    def observe(self, handles, scheduled, rank):
        result = self.output
        finished_rows = []
        for value in handles:
            pointer = int(value)
            total = result.get_draft_tok(pointer)
            finished = result.get_finished(pointer)
            if total <= 1 and not finished:
                continue
            key = result.get_request_id(pointer)
            counters = self.live.setdefault(key, [0, 0, 0])
            if total > 1:
                draft = total - 1
                accepted = result.get_accept_tok(pointer) - 1
                if not 0 <= accepted <= draft:
                    raise ValueError("Invalid RequestOutput speculative counts")
                counters[0] += 1
                counters[1] += draft
                counters[2] += accepted
            if finished:
                finished_rows.append((key, result.get_num_output_tokens(pointer), self.live.pop(key)))
        if not finished_rows:
            return

        wanted = {key for key, _, _ in finished_rows}
        matched = {seq.request_id: seq for seq in scheduled if seq.request_id in wanted}
        now = time.time_ns()
        with self.path.open("a") as writer:
            for key, outputs, (verify_rounds, proposed, accepted) in finished_rows:
                seq = matched.get(key)
                prefix_hash = None
                if seq is not None:
                    count = min(128, seq.get_prompt_len())
                    tokens = seq.data.get_token_ids()[:count]
                    prefix_hash = sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()
                row = {
                    "request_id_sha256": sha256(key.encode()).hexdigest(),
                    "prompt_token_prefix_sha256": prefix_hash,
                    "rank": rank,
                    "finished_wall_epoch_ns": now,
                    "output_tokens": outputs,
                    "speculative_rounds_with_golden_output": verify_rounds,
                    "proposed_draft_tokens": proposed,
                    "accepted_draft_tokens": accepted,
                }
                writer.write(json.dumps(row) + "\n")
