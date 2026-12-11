"""Add the archived eager FFN residual reuse to the cold-64K replay candidate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_pr3011_hc_post_reuse import FFN_CALL, FFN_REUSE, POST_METHOD, replace_once


INPUT_SHA = {
    "model": "d5324541c7c0fa3780b44c0fc8bdba0c94441c547f128809c78acd4f7cf546d3",
    "launcher": "f2211eb7139100f1442b280112a885235cbfba624f6d74633e39cd4ba4520507",
}


def model(source):
    previous = """        hidden = self.hc.hc_post(x, residual, attn_post, attn_comb)

        residual = hidden
"""
    if source.count(previous) != 1:
        raise ValueError("The FFN residual must be the fresh attention epilogue output")
    marker = "    @staticmethod\n    def make_identity_pre_mix"
    reuse = replace_once(POST_METHOD, "        for start in range", """        if not getattr(self, '_task18_ffn_hc_reuse_seen', False):
            logger.info(f'TASK18_FFN_HC_REUSE rows={x.size(0)} tile_rows={tile_rows}')
            self._task18_ffn_hc_reuse_seen = True
        for start in range""")
    source = replace_once(source, marker, reuse + marker)
    source = replace_once(source, FFN_CALL, FFN_REUSE)
    compile(source, "deepseek_v41.py", "exec")
    return source


def launcher(source):
    marker = "mv -- replay-hc-model-binding.json.next replay-hc-model-binding.json\n"
    return replace_once(source, marker, marker + """python3 -B prepare_xllm_cold64_receive_ffn_hc_reuse.py model deepseek_v41.py >ffn-hc-model-binding.json.next
mv -- ffn-hc-model-binding.json.next ffn-hc-model-binding.json
""")


def prepare(kind, source, output):
    before = source.read_bytes()
    digest = sha256(before).hexdigest()
    if digest != INPUT_SHA[kind]:
        raise ValueError(f"Unexpected {kind} preimage for the replay tiling arm")
    rendered = {"model": model, "launcher": launcher}[kind](before.decode()).encode()
    temporary = output.with_name(output.name + ".ffn-hc-next")
    with temporary.open("xb") as file:
        file.write(rendered)
    temporary.replace(output)
    return {"kind": kind, "source_sha256": digest, "candidate_sha256": sha256(rendered).hexdigest(),
            "ffn_hc_tile_rows": 512}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=tuple(INPUT_SHA))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(prepare(args.kind, args.source, args.destination or args.source), indent=2))
