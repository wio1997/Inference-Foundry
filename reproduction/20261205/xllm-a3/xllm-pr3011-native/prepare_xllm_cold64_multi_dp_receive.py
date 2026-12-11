"""Use the three device-validated A3 receive tiers in the cold-64K eager arm."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from prepare_pr3011_hc_post_reuse import replace_once


INPUT_SHA = {
    "model": "ad15f7b2941eaeb1739c267f655a4af972d46aa82f8e8ec67d960a1ca0887cf1",
    "launcher": "c1e9735cbf6d7edfc20788be3585e5ecf9e7d1efd21dace84101b886b6d74465",
}


def model(source):
    source = replace_once(source, "Limit full tiles to 24576 routes when the host activity mask proves it safe.",
                          "Choose a verified receive tier from the host activity mask of full tiles.")
    source = replace_once(
        source, "        limits.append(24576 if start + 1024 <= dispatch_rows and 0 < active <= 4096 else 0)\n",
        """        if start + 1024 <= dispatch_rows and 0 < active <= 12288:
            limits.append(((active + 4095) // 4096) * 24576)
        else:
            limits.append(0)
""",
    )
    compile(source, "deepseek_v41.py", "exec")
    function, = (node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "_task18_a3_eager_receive_limits")
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "deepseek_v41.py", "exec"), scope)
    limits = scope[function.name]
    cases = (
        ((8192, 8192, 8192, 8192), (8192, 8192, 8192, 8192), 2048, (0, 0)),
        ((8192, 8192, 8192, 1), (8192, 8192, 8192, 0), 2048, (73728, 73728)),
        ((1, 1, 8192, 24576), (0, 0, 8192, 24576), 6144, (49152, 49152, 24576, 24576, 24576, 24576)),
        ((8192, 8192, 1, 1), (8192, 8192, 1, 0), 2048, (73728, 49152)),
        ((4097, 1, 1, 1), (4097, 0, 0, 0), 1025, (24576, 0)),
        ((4096, 1, 1, 1), (0, 0, 0, 0), 1024, (0,)),
        ((4096, 0, 1, 1), (4096, 0, 0, 0), 1024, (0,)),
    )
    for execution, raw, rows, expected in cases:
        assert limits(execution, raw, rows) == expected, (execution, raw, rows)
    return source, len(cases)


def launcher(source):
    marker = "mv -- ffn-hc-model-binding.json.next ffn-hc-model-binding.json\n"
    rendered = replace_once(source, marker, marker + """python3 -B prepare_xllm_cold64_multi_dp_receive.py model deepseek_v41.py >multi-dp-model-binding.json.next
mv -- multi-dp-model-binding.json.next multi-dp-model-binding.json
""")
    return rendered, None


def prepare(kind, source, output):
    before = source.read_bytes()
    digest = sha256(before).hexdigest()
    if digest != INPUT_SHA[kind]:
        raise ValueError(f"Unexpected {kind} preimage for the FFN residual reuse arm")
    rendered, cases = {"model": model, "launcher": launcher}[kind](before.decode())
    raw = rendered.encode()
    temporary = output.with_name(output.name + ".multi-dp-next")
    with temporary.open("xb") as file:
        file.write(raw)
    temporary.replace(output)
    return {"kind": kind, "source_sha256": digest, "candidate_sha256": sha256(raw).hexdigest(),
            "cpu_boundary_cases": cases, "receive_limits": [24576, 49152, 73728]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=tuple(INPUT_SHA))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(prepare(args.kind, args.source, args.destination or args.source), indent=2))
