"""Use a common, bounded MC2 schedule only in A3 W8A8 YoCo consumer Prefill."""

from hashlib import sha256
from pathlib import Path
import sys


BASE_MOE = "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb"


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Unexpected DeepInfer anchor: {old.strip()[:80]}")
    return code.replace(old, new, 1)


def render(code):
    code = replace_once(code, "from functools import partial\n", "from functools import partial\nfrom itertools import islice\n")
    code = replace_once(code, "        self.use_community_moe = self.use_community_bf16 or self.use_community_w4a8 or self.use_w8a8\n",
                        """        self.use_community_moe = self.use_community_bf16 or self.use_community_w4a8 or self.use_w8a8
        # The C++ compact CP mirror adds two blocks of ceil(keep / (2*CP))
        # per request. The scheduler bounds the number of requests per DP.
        self._task18_compact_mc2_bound = 0
        if (self.use_w8a8 and self.ep_size == 16
                and envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE == "compact"
                and cfg.get("n_prefill_layer", self.num_layers) <= self.layer_idx < self.num_layers):
            cp_size = PG.context_parallel_group().size()
            keep = envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
            if cp_size == 4 and keep > 0:
                self._task18_compact_mc2_bound = cfg.max_num_seqs * 2 * ((keep + 2 * cp_size - 1) // (2 * cp_size))
""")
    code = replace_once(code, "    def _prefill_moe_cpu_sync(self, input_metadata: InputMetadata) -> bool:\n",
                        """    def _uses_compact_mc2(self, input_metadata: InputMetadata) -> bool:
        # Layer and configuration are identical on every EP rank. An idle
        # sender must choose the same transport as a rank with real rows.
        return input_metadata.is_prompt and self._task18_compact_mc2_bound > 0

    def _prefill_moe_cpu_sync(self, input_metadata: InputMetadata) -> bool:
        if self._uses_compact_mc2(input_metadata):
            return False
""")
    return replace_once(code, """                for start, stop, chunk, ids, weights, mask in self.community_moe.input_chunks(
                    hidden_states_bf16, topk_idx, topk_weights, input_metadata.valid_token_mask,
                    is_prompt=input_metadata.is_prompt,
                ):
""", """                chunks = self.community_moe.input_chunks(
                    hidden_states_bf16, topk_idx, topk_weights, input_metadata.valid_token_mask,
                    is_prompt=input_metadata.is_prompt,
                )
                if self._uses_compact_mc2(input_metadata):
                    bound = self._task18_compact_mc2_bound
                    chunk_rows = self.community_moe.chunk_rows
                    rounds = (bound + chunk_rows - 1) // chunk_rows
                    assert hidden_states_bf16.shape[0] <= bound and rounds <= self.community_moe.prefill_rounds
                    chunks = islice(chunks, rounds)
                    if not getattr(self, "_task18_compact_mc2_logged", False):
                        logger.info("TASK18_COMPACT_MC2 rank=%s layer=%s rows=%s bound=%s rounds=%s full_rounds=%s",
                                    self.ep_rank, self.layer_idx, hidden_states_bf16.shape[0], bound, rounds,
                                    self.community_moe.prefill_rounds)
                        self._task18_compact_mc2_logged = True
                for start, stop, chunk, ids, weights, mask in chunks:
""")


def main():
    src, dst = map(Path, sys.argv[1:])
    raw = src.read_bytes()
    if sha256(raw).hexdigest() != BASE_MOE:
        raise ValueError("Expected the measured community AllToAll MoE source")
    result = render(raw.decode()).encode()
    compile(result, str(dst), "exec")
    with dst.open("xb") as handle:
        handle.write(result)


if __name__ == "__main__":
    main()
