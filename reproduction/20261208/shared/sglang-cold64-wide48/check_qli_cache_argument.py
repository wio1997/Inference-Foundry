"""Check the actual row-local preparation keeps the key cache at both QLI entry points."""

import argparse
import ast
from hashlib import sha256
import json
import logging
from pathlib import Path
from types import SimpleNamespace


class AtBinding(Exception):
    pass


class Rows:
    def __init__(self, size):
        self.shape = (size,)

    def __getitem__(self, section):
        return Rows(section.stop - section.start)

    def to(self, dtype):
        return self


def check(path):
    raw = path.read_bytes()
    tree = ast.parse(raw, path.name)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_local_qli"]
    assert len(tree.body) == 1
    verified = []
    for total in (8192, 12288):
        for mode in (1, 2, 3):
            key_cache, receipts = object(), []

            def virtual_score(_partition, _q, _scale, _weights, key, *_):
                assert key is key_cache, "virtual score dropped the key cache"
                receipts.append("virtual_score")
                return None

            def call(_bindings, _plan, _q, _scale, _weights, key, *_, **options):
                assert key is key_cache, "native score dropped the key cache"
                assert options["mode"] == mode and options["query_is_local"] is True
                receipts.append("native_score")
                raise AtBinding

            env = {"_WIDE_REPORTED": set(), "torch": SimpleNamespace(float16=object()), "logging": logging,
                   "call_local_qli": call}
            exec(compile(tree, path.name, "exec"), env)
            part = SimpleNamespace(plan=SimpleNamespace(world=4, rows=total//4, total_rows=total, ratio=2,
                                                        start=0, end=total//4),
                                   tp_rank=4, bindings=None, metadata=None,
                                   virtual_pages=SimpleNamespace(score=virtual_score, observe_source=lambda _: None))
            try:
                env["prepare_local_qli"](part, Rows(total), Rows(total), Rows(total), key_cache, None, None,
                                         mode=mode, candidates=None, candidate_blocks=None, candidate_block_size=128,
                                         topk=512, quantize_query=lambda tensor:(tensor, None), finalize_indices=None,
                                         gather_into=None, indices_output=None, lengths_output=None)
            except AtBinding:
                expected = ["virtual_score", "native_score"] if mode == 2 else ["native_score"]
                assert receipts == expected
                verified.append({"rows": total, "mode": mode, "verified_keys_at": receipts})
            else:
                raise AssertionError("Test did not reach QLI binding")
    return {"scope": "Runs the real preparation function up to QLI calls using typed identity sentinels.",
            "preparation_sha256": sha256(raw).hexdigest(), "cases": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(check(parser.parse_args().source), indent=2))
