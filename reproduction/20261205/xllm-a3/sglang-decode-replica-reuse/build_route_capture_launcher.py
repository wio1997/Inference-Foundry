"""Wire a staged route probe into the existing isolated SGLang trace launcher."""

import argparse
import hashlib
from pathlib import Path

from stage_decode_route_overlay import FUSEEP_SHA, change


def build(launcher):
    launcher = change(
        launcher, "import json\nfrom pathlib import Path\n",
        "import json\nimport os\nfrom pathlib import Path\n",
    )
    anchor = "argv[2:2] = ['--label', 'task=TASK-18', '--label', f'task18.run={name}']\n"
    launcher = change(
        launcher, anchor,
        f'''route = Path(os.environ["TASK18_SGLANG_ROUTE_CAPTURE_OVERLAY"]).resolve(strict=True)
if route.name != "overlay" or not route.parent.name.startswith("sglang-decode-route-capture."):
    raise ValueError("Unexpected route capture overlay directory")
if (route.parent / "cpu-preflight.exit").read_text().strip() != "0":
    raise ValueError("Route capture overlay has not passed CPU preflight")
receipt = json.loads((route.parent / "patch-receipt.json").read_bytes())
for filename, record in receipt.items():
    if hashlib.sha256((route / filename).read_bytes()).hexdigest() != record["overlay_sha256"]:
        raise ValueError(f"Route capture source changed: {{filename}}")
fuseep_path = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
target, = (i for i, part in enumerate(argv) if argv[i - 1] == "-v" and part.endswith(f":{{fuseep_path}}:ro"))
original = Path(argv[target].split(":", 1)[0])
if hashlib.sha256(original.read_bytes()).hexdigest() != "{FUSEEP_SHA}":
    raise ValueError("The mounted FuseEP base does not match the route overlay")
argv[target] = f"{{route}}/fuseep_dsv41.py:{{fuseep_path}}:ro"
pythonpath, = (i for i, part in enumerate(argv) if argv[i - 1] == "-e" and part.startswith("PYTHONPATH="))
argv[pythonpath] = "PYTHONPATH=/decode-route-code:" + argv[pythonpath].split("=", 1)[1]
entry = argv.index("--entrypoint")
graph = "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
argv[entry:entry] = [
    "-v", f"{{route}}:/decode-route-code:ro",
    "-v", f"{{route}}/decode_cuda_graph_runner.py:{{graph}}:ro",
    "-e", "SGLANG_TASK18_DECODE_ROUTE_CAPTURE_DIR=/request-trace-events/decode-route",
]
(out / "events" / "decode-route").mkdir()
(out / "decode-route-overlay.json").write_text(json.dumps(receipt, indent=2) + "\\n")
''' + anchor,
    )
    private_guard = '  source "$local_tools/acquire_910c_node.sh"\n'
    if private_guard not in launcher:
        launcher = change(launcher, '  source "$root/acquire_910c_node.sh"\n', private_guard)
    anchor = 'python3 "$ready" --engine sglang --container "$name" >"$out/ready.json"\n'
    launcher = change(launcher, anchor, anchor + 'touch "$out/events/decode-route/ARMED"\n')
    return launcher + '''
routes=("$out/events/decode-route/"ep*-replay*.json)
printf '%s\\n' "${#routes[@]}" >"$out/decode-route-files.count"
(("${#routes[@]}" > 0))
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    with args.output.open("x") as output:
        output.write(build(raw.decode()))
    print(hashlib.sha256(raw).hexdigest())
