"""Prepare the pinned xLLM #3011 eager FFN residual reuse and its launcher."""

import argparse
import hashlib
from pathlib import Path


MODEL_SHA = "53956c76c5e93b0f74e8bd227469a7a06196a8d0e0ff06e44d1623106125368f"
RUNNER_SHA = "86e3c4546662b4a9cd70a455fae84c7ff8da957e1a437627968e0aa784c0c3a8"

POST_METHOD = """    def hc_post_reuse_owned(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        tile_rows = 512
        if x.size(0) <= tile_rows or not residual.is_contiguous() or x.dtype != residual.dtype:
            return self.hc_post(x, residual, post, comb)
        for start in range(0, x.size(0), tile_rows):
            end = min(x.size(0), start + tile_rows)
            target = residual[start:end]
            target.copy_(self.hc_post(x[start:end], target, post[start:end], comb[start:end]))
        return residual

"""

FFN_CALL = "        hidden = self.hc.hc_post(x, residual, ffn_post, ffn_comb)\n"
FFN_REUSE = """        # This residual is the attention epilogue's fresh output. Each
        # native call consumes only the rows it replaces.
        if x.device.type in ("npu", "privateuseone") and not in_acl_graph():
            hidden = self.hc.hc_post_reuse_owned(x, residual, ffn_post, ffn_comb)
        else:
            hidden = self.hc.hc_post(x, residual, ffn_post, ffn_comb)
"""

REPLAY_PRE = """    def hc_pre_replay(self, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        tile_rows = 512
        if x.size(0) <= tile_rows or x.device.type not in ("npu", "privateuseone") or in_acl_graph():
            return self.hc_pre(x, pre_mix)
        output = x.new_empty((x.size(0), x.size(-1)))
        for start in range(0, x.size(0), tile_rows):
            end = min(start + tile_rows, x.size(0))
            output[start:end].copy_(self.hc_pre(x[start:end], pre_mix[start:end]))
        return output

"""
REPLAY_CALL = """        x = self.input_layernorm(self.hc.hc_pre(hidden, pre_mix))
        self.self_attn.prepare_decoder_replay_kv(x, positions, cos_sin_cache)
"""

MOUNT = """hc_model="$package/xllm/python/models/deepseek_v41.py"
[[ $(sha256sum "$hc_model" | cut -d ' ' -f 1) == """ + MODEL_SHA + """ ]]
hc_overlay=$(realpath -- "${TASK18_XLLM_PR3011_HC_POST_OVERLAY:?}")
[[ -n "$pr3011_mc2_prefill_model" && "$hc_overlay" == "$root/pr3011-cold-tier."* && -s "$hc_overlay" ]]
python_overlays+=(-v "$hc_overlay:$hc_model:ro")
"""
VERIFY_MOUNT = """hc_expected=$(sha256sum "$hc_overlay" | cut -d ' ' -f 1)
hc_measured=$(docker exec "$name" sha256sum "$hc_model" | cut -d ' ' -f 1)
[[ "$hc_expected" == "$hc_measured" ]]
printf '%s\\n' "$hc_measured" >"$run/hc-post-overlay.sha256"
"""


def pinned_text(path: Path, digest: str) -> str:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected preimage for {path.name}")
    return data.decode()


def replace_once(code: str, text: str, updated: str) -> str:
    if code.count(text) != 1:
        raise ValueError(f"Expected one preparation anchor: {text[:80]!r}")
    return code.replace(text, updated, 1)


def prepare_model(source: Path, replay_pre_tiles: bool = False) -> str:
    code = pinned_text(source, MODEL_SHA)
    marker = "    @staticmethod\n    def make_identity_pre_mix"
    code = replace_once(code, marker, POST_METHOD + marker)
    code = replace_once(code, FFN_CALL, FFN_REUSE)
    if replay_pre_tiles:
        code = replace_once(code, marker, REPLAY_PRE + marker)
        code = replace_once(code, REPLAY_CALL, REPLAY_CALL.replace("self.hc.hc_pre(", "self.hc.hc_pre_replay("))
    compile(code, source.name, "exec")
    return code


def prepare_runner(source: Path) -> str:
    code = pinned_text(source, RUNNER_SHA)
    marker = 'if [[ -n "$pr3011_mc2_prefill_model" ]]; then\n  mc2_model='
    code = replace_once(code, marker, MOUNT + marker)
    marker = 'mv -- "$run/models.json.next" "$run/models.json"\n'
    return replace_once(code, marker, marker + VERIFY_MOUNT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_model", type=Path)
    parser.add_argument("source_runner", type=Path)
    parser.add_argument("candidate_model", type=Path)
    parser.add_argument("candidate_runner", type=Path)
    parser.add_argument("--replay-pre-tiles", action="store_true")
    args = parser.parse_args()
    model, runner = prepare_model(args.source_model, args.replay_pre_tiles), prepare_runner(args.source_runner)
    with args.candidate_model.open("x") as stream:
        stream.write(model)
    with args.candidate_runner.open("x") as stream:
        stream.write(runner)


if __name__ == "__main__":
    main()
