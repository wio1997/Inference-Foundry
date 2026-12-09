"""Capture TP-aligned DSpark verify tiers from the fixed SGLang graph runner."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA256 = "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError("The pinned decode graph runner no longer has the expected source anchor")
    return code.replace(old, new, 1)


def prepare(source, singleton_only=False):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected decode graph runner")
    code = raw.decode()
    old = """    def _build_ragged_verify_token_buckets(self) -> list[int]:
        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})
"""
    new = """    def _uses_short_verify_capture_grid(self) -> bool:
        parallel = get_parallel()
        return (
            self.ragged_verify_mode
            and self.captured_req_width == 5
            and self.capture_bs == [4]
            and self.require_mlp_tp_gather
            and parallel.attn_tp_size == 4
            and parallel.attn_cp_size == 1
            and not self.enable_torch_compile
            and not envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get()
        )

    def _build_ragged_verify_token_buckets(self) -> list[int]:
        if self._uses_short_verify_capture_grid():
            # Keep five rows per live request and round the token extent for TP gather.
            alignment = get_parallel().attn_tp_size
            return [((bs * self.captured_req_width + alignment - 1) // alignment) * alignment
                    for bs in range(1, self.max_bs + 1)]
        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})
"""
    code = replace_once(code, old, new)
    if singleton_only:
        code = replace_once(code, "for bs in range(1, self.max_bs + 1)]", "for bs in (1, self.max_bs)]")
    old = """        capture_range = (
            tqdm.tqdm(list(reversed(self.capture_bs)))
            if get_parallel().tp_rank == 0
            else reversed(self.capture_bs)
        )
"""
    new = """        short_grid = self._uses_short_verify_capture_grid()
        if short_grid:
            capture_shapes = [(self._ragged_capture_slots(tokens), tokens)
                              for tokens in reversed(self.capture_num_tokens)]
            logger.info("DSpark aligned compact target verify graph token tiers: %s",
                        self.capture_num_tokens)
        else:
            capture_shapes = [(bs, bs * self.captured_req_width)
                              for bs in reversed(self.capture_bs)]
        capture_range = (
            tqdm.tqdm(capture_shapes) if get_parallel().tp_rank == 0 else capture_shapes
        )
"""
    code = replace_once(code, old, new)
    code = replace_once(code, "        for bs in capture_range:\n", "        for bs, num_tokens in capture_range:\n")
    code = replace_once(code, "                                    num_tokens=bs * self.captured_req_width,\n",
                        "                                    num_tokens=num_tokens,\n")
    code = replace_once(code, """                                    attention_variant,
                                )
        _set_capture_attention_variant(None)
""", """                                    attention_variant,
                                    **({"capture_num_tokens": num_tokens} if short_grid else {}),
                                )
        _set_capture_attention_variant(None)
""")
    code = replace_once(code, """        attention_variant: Optional[str] = None,
    ):
        num_tokens = size * self.captured_req_width
""", """        attention_variant: Optional[str] = None,
        *,
        capture_num_tokens: Optional[int] = None,
    ):
        num_tokens = size * self.captured_req_width if capture_num_tokens is None else capture_num_tokens
""")
    compile(code, source.name, "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--singleton-only", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        stream.write(prepare(args.source, args.singleton_only))
