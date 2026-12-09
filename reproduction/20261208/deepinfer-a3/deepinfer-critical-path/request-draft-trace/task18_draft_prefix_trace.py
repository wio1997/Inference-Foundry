"""Capture a short emitted-token prefix for one exact input in a diagnostic run."""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct

INPUT_PREFIX = 128
OUTPUT_PREFIX = 32


class DraftPrefixTrace:
    def __init__(self, directory, target_prefix_sha, output):
        if len(target_prefix_sha) != 64 or any(c not in "0123456789abcdef" for c in target_prefix_sha):
            raise ValueError("Expected the frozen input token-prefix SHA-256")
        self.path = Path(directory) / f"draft-prefix-{os.getpid()}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.target_prefix_sha = target_prefix_sha
        self.output = output
        self.examined = set()
        self.request = None
        self.tokens = []
        self.steps = []
        self.step = 0
        self.written = False

    def find_request(self, scheduled):
        for seq in scheduled:
            if seq.request_id in self.examined:
                continue
            self.examined.add(seq.request_id)
            if seq.get_prompt_len() < INPUT_PREFIX:
                continue
            tokens = seq.data.get_token_ids()[:INPUT_PREFIX]
            digest = sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()
            if digest == self.target_prefix_sha:
                if self.request is not None:
                    raise ValueError("The target token prefix matches multiple requests in the batch")
                self.request = seq.request_id

    def observe(self, handles, scheduler_outputs, rank):
        if self.written:
            return
        self.step += 1
        scheduled = scheduler_outputs.scheduled_seqs
        if self.request is None:
            self.find_request(scheduled)
        if self.request is None:
            return

        finished = False
        for value in handles:
            pointer = int(value)
            if self.output.get_request_id(pointer) != self.request:
                continue
            finished = finished or self.output.get_finished(pointer)
            number = self.output.get_num_output_tokens(pointer)
            token = self.output.get_token_id(pointer)
            if not 1 <= number <= OUTPUT_PREFIX or token < 0:
                continue
            if number <= len(self.tokens):
                if self.tokens[number - 1] != token:
                    raise ValueError("An emitted prefix position changed")
                continue
            if number != len(self.tokens) + 1:
                raise ValueError("The retained output prefix is not contiguous")
            self.tokens.append(token)
            self.steps.append({
                "position": number, "observer_step": self.step,
                "prefix_sha256": sha256(struct.pack(f"<{number}i", *self.tokens)).hexdigest(),
                "prompt_run": bool(scheduler_outputs.prompt_run),
                "scheduled_sequences": len(scheduled),
                "batch_tokens": scheduler_outputs.num_batched_tokens,
                "reported_draft_tokens_with_golden": self.output.get_draft_tok(pointer),
                "reported_accepted_tokens_with_golden": self.output.get_accept_tok(pointer),
            })

        if finished or len(self.tokens) == OUTPUT_PREFIX:
            data = {
                "scope": "Native emitted token prefixes. Round proposal counts live on the golden output; other outputs can carry default counts.",
                "prompt_token_prefix_sha256": self.target_prefix_sha,
                "request_id_sha256": sha256(self.request.encode()).hexdigest(),
                "rank": rank,
                "complete_prefix": len(self.tokens) == OUTPUT_PREFIX,
                "positions": self.steps,
            }
            with self.path.open("x") as stream:
                json.dump(data, stream, indent=2)
                stream.write("\n")
            self.written = True
