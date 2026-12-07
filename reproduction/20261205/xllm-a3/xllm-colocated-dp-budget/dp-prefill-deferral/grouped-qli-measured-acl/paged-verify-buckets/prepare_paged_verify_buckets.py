"""Add the device-verified short verify buckets to the measured grouped runtime."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


ATTENTION_SHA = "3a568fccae3fe0bf89a12c52221631ebbe9c8d24e3dbaa22d27ea67e53176825"
LAUNCH_SHA = "ae84631a315ce1e0be49cde628bfdda496f8ee58b6ea260dd065d29132c683df"
BUCKETS = ((1, 34816), (1, 67584), (2, 17408), (2, 33792), (2, 66560))


def digest(source):
    return hashlib.sha256(source).hexdigest()


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Measured anchor changed: {original.strip()}")
    return source.replace(original, replacement, 1)


def attention(source):
    if digest(source) != ATTENTION_SHA:
        raise ValueError("Expected the measured grouped attention source")
    raw = source.decode()
    flag = '_ENABLE_PAGED_DECODE = os.environ.get("XLLM_V41_CSA2_PAGED_DECODE") == "1"\n'
    raw = replace_once(raw, flag, flag + (
        '_ENABLE_PAGED_VERIFY_BUCKETS = os.environ.get("XLLM_V41_CSA2_PAGED_VERIFY_BUCKETS") == "1"\n'
        f"_PAGED_VERIFY_BUCKETS = {BUCKETS!r}\n"
        "_PAGED_VERIFY_BUCKETS_LOGGED = set()\n"
    ))
    start = "        paged_decode = (\n"
    raw = replace_once(raw, start, """        paged_verify_bucket = (
            _ENABLE_PAGED_VERIFY_BUCKETS
            and (ratio, capacity) in _PAGED_VERIFY_BUCKETS
            and len(q_lens) == 4
            and all(rows == 5 for rows in q_lens)
        )
""" + start)
    raw = replace_once(raw, "            and capacity >= 131072\n",
                       "            and (capacity >= 131072 or paged_verify_bucket)\n")
    anchor = "        compressed_rows = torch.arange(capacity, device=q.device) if capacity > 0 and not paged_decode else None\n"
    raw = replace_once(raw, anchor, """        if paged_decode and paged_verify_bucket and (ratio, capacity) not in _PAGED_VERIFY_BUCKETS_LOGGED:
            _PAGED_VERIFY_BUCKETS_LOGGED.add((ratio, capacity))
            logger.info("TASK18_PAGED_VERIFY_BUCKET ratio=%d capacity=%d slots=4 query_width=5", ratio, capacity)
""" + anchor)
    compile(raw, "csa2_attention.py", "exec")
    return raw


def launcher(source):
    if digest(source) != LAUNCH_SHA:
        raise ValueError("Expected the validated grouped recovery launcher")
    raw = source.decode()
    anchor = '''        -e XLLM_V41_NATIVE_QLI_WITNESS=1
      )
      ;;
'''
    change = '''        -e XLLM_V41_NATIVE_QLI_WITNESS=1
      )
      if [[ "${TASK18_XLLM_PAGED_VERIFY_BUCKETS:-0}" == 1 ]]; then
        python_overlays+=(-e XLLM_V41_CSA2_PAGED_VERIFY_BUCKETS=1)
      fi
      ;;
'''
    return replace_once(raw, anchor, change)


def check_gate(source):
    tree = ast.parse(source)
    assignments = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            target = item.targets[0].id
            if target in ("paged_decode", "paged_verify_bucket"):
                if target in assignments:
                    raise ValueError(f"Ambiguous actual {target} assignment")
                assignments[target] = compile(ast.Expression(item.value), "csa2_attention.py", "eval")

    def gate(ratio, capacity, q_lens, enabled=True, graph=True, paged=True, tables=True):
        env = dict(ratio=ratio, capacity=capacity, q_lens=q_lens,
                   _ENABLE_PAGED_VERIFY_BUCKETS=enabled, _PAGED_VERIFY_BUCKETS=BUCKETS,
                   _ENABLE_PAGED_DECODE=paged, dsa=SimpleNamespace(is_acl_graph=graph),
                   shared=SimpleNamespace(key_cache=object() if tables else None,
                                           key_block_table=SimpleNamespace(numel=lambda: 1)))
        env["paged_verify_bucket"] = eval(assignments["paged_verify_bucket"], env)
        return eval(assignments["paged_decode"], env)

    for ratio, capacity in BUCKETS:
        assert gate(ratio, capacity, [5, 5, 5, 5])
        assert not gate(ratio, capacity, [5, 5, 5, 5], enabled=False)
    assert gate(2, 132096, [5, 5], enabled=False)
    assert gate(1, 34816, (5, 5, 5, 5))
    assert not gate(1, 34816, [5, 5])
    assert not gate(1, 34816, [1, 1, 1, 1])
    assert not gate(2, 34816, [5, 5, 5, 5])
    assert not gate(1, 34816, [5, 5, 5, 5], graph=False)
    assert not gate(1, 34816, [5, 5, 5, 5], paged=False)
    assert not gate(1, 34816, [5, 5, 5, 5], tables=False)
    return 18


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    updated_attention = attention((args.source / "csa2_attention.py").read_bytes())
    updated_launcher = launcher((args.source / "run-xllm-grouped-recovery.sh").read_bytes())
    gate_cases = check_gate(updated_attention)
    args.output.mkdir(exist_ok=False)
    (args.output / "csa2_attention.py").write_text(updated_attention)
    (args.output / "run-xllm-grouped-recovery.sh").write_text(updated_launcher)
    print(json.dumps({"input_sha256": ATTENTION_SHA,
                      "attention_sha256": digest(updated_attention.encode()),
                      "launch_sha256": digest(updated_launcher.encode()),
                      "capacity_buckets": BUCKETS, "checked_gate_cases": gate_cases},
                     indent=2))
