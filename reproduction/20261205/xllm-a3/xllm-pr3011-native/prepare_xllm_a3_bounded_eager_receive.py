"""Stage the measured A3 receive limit in the pinned xLLM eager replay."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


MODEL_PIN = "ff3e54279b7bbb2899b091bd84a4512eb95d8dd068a3e2136847ad555963046c"
LAUNCHER_PIN = "f0454ce415d034500d6e80f3bb1bf594871b137a1275c2dec480a5edcde986ba"
MODEL_CLASS = "class DeepseekV41MegaMoE(DeepseekV4MoE):"
HELPER = '''def _task18_a3_eager_receive_limits(execution, raw, dispatch_rows):
    """Limit full tiles to 24576 routes when the host activity mask proves it safe."""
    if len(execution) != 4 or len(raw) != 4 or any(
        type(count) is not int or count <= 0 or type(live) is not int or not 0 <= live <= count
        for count, live in zip(execution, raw)
    ):
        return (0,) * ((dispatch_rows + 1023) // 1024)
    valid_rows = []
    for count, live in zip(execution, raw):
        shard = (count + 3) // 4
        valid_rows.extend(max(0, min(shard, live - tp_rank * shard)) for tp_rank in range(4))
    limits = []
    for start in range(0, dispatch_rows, 1024):
        active = sum(max(0, min(1024, rows - start)) for rows in valid_rows)
        limits.append(24576 if start + 1024 <= dispatch_rows and 0 < active <= 4096 else 0)
    return tuple(limits)


'''
CALL_SITE = '''        receive_limits = (0,) * ((layout.dispatch_tokens + rows - 1) // rows)
        if (
            not graph and capacity == rows == 1024 and not self.w4a8_dynamic
            and (cfg.tp_size, cfg.dp_size, cfg.ep_size) == (4, 4, 16)
            and (hidden.size(-1), self.num_total_experts, indices.size(-1)) == (5120, 384, 6)
        ):
            receive_key = ("v41_mega_moe_eager_receive", layout.dispatch_tokens)
            cache = ctx.layer_shared_cache
            if receive_key not in cache:
                cache[receive_key] = _task18_a3_eager_receive_limits(
                    metadata.dp_execution_token_counts,
                    metadata.raw_dp_execution_token_counts,
                    layout.dispatch_tokens,
                )
                logger.info(f"TASK18_A3_EAGER_RECEIVE limits={cache[receive_key]} "
                            f"raw_rows={tuple(metadata.raw_dp_execution_token_counts)}")
            receive_limits = cache[receive_key]
'''


def sha(data):
    return sha256(data).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Patch anchor must occur exactly once: {old!r}")
    return source.replace(old, new, 1)


def patch_model(data):
    if sha(data) != MODEL_PIN:
        raise ValueError("Unexpected xLLM 1024-row eager baseline")
    header, body = data.decode().split(MODEL_CLASS, 1)
    body, tail = body.split("class DeepseekV41DecoderLayer", 1)
    body = replace_once(body, "        routed = [\n", CALL_SITE + "        routed = [\n")
    body = replace_once(body, "                x_active_mask=mask,\n",
                        "                x_active_mask=mask,\n                max_recv_token_num=max_recv,\n")
    body = replace_once(body, "for inputs, ids, probs, mask in zip(",
                        "for inputs, ids, probs, mask, max_recv in zip(")
    body = replace_once(body, "                active_mask.split(rows),\n",
                        "                active_mask.split(rows),\n                receive_limits,\n")
    source = header + HELPER + MODEL_CLASS + body + "class DeepseekV41DecoderLayer" + tail
    compile(source, "deepseek_v41.py", "exec")
    return source


def patch_launcher(data):
    if sha(data) != LAUNCHER_PIN:
        raise ValueError("Unexpected xLLM cold 64K launch recipe")
    anchor = "fi\n\nunset TASK18_XLLM_PR3011_TRITON_SEED"
    insert = '''fi
python3 -B prepare_xllm_a3_bounded_eager_receive.py model deepseek_v41.py >receive-model-binding.json.next
mv -- receive-model-binding.json.next receive-model-binding.json

unset TASK18_XLLM_PR3011_TRITON_SEED'''
    return replace_once(data.decode(), anchor, insert)


def preflight():
    scope = {}
    exec(compile(ast.parse(HELPER), "<receive helper>", "exec"), scope)
    limits = scope["_task18_a3_eager_receive_limits"]
    cases = (
        ((4096, 4096, 4096, 4096), (4096, 4096, 4096, 4096), 1024, (0,)),
        ((4096, 1, 1, 1), (4096, 0, 0, 0), 1024, (24576,)),
        ((4096, 1, 1, 1), (4096, 1, 0, 0), 1024, (0,)),
        ((8192, 1, 1, 1), (8192, 0, 0, 0), 2048, (24576, 24576)),
        ((8192, 4100, 17, 1), (8017, 4099, 16, 0), 2048, (0, 24576)),
        ((4097, 1, 1, 1), (4097, 0, 0, 0), 1025, (24576, 0)),
        ((4096, 1, 1, 1), (0, 0, 0, 0), 1024, (0,)),
        ((4096, 0, 1, 1), (4096, 0, 0, 0), 1024, (0,)),
    )
    for execution, raw, rows, expected in cases:
        assert limits(execution, raw, rows) == expected, (execution, raw, rows)
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("model", "launcher"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    checked = preflight()
    original = args.source.read_bytes()
    candidate = (patch_model if args.kind == "model" else patch_launcher)(original).encode()
    output = args.destination or args.source
    temporary = output.with_name(f"{output.name}.receive-next")
    with temporary.open("xb") as file:
        file.write(candidate)
    temporary.replace(output)
    print(json.dumps({"type": args.kind, "source_sha256": sha(original), "candidate_sha256": sha(candidate),
                      "cpu_boundary_cases": checked}, indent=2))
