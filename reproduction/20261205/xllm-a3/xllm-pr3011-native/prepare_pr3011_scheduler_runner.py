"""Render a private benchmark launcher with the linked scheduler binary."""

import hashlib
from pathlib import Path
import sys


RUNNER = "a32060fca716d888479c8a1772543ba4846552b1689a4ab95d26561209c62390"
BASE_ENGINE = "19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda"


def once(code, marker, new):
    if code.count(marker) != 1:
        raise ValueError(f"Unexpected launch anchor: {marker.strip()}")
    return code.replace(marker, new)


def prepare(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != RUNNER:
        raise ValueError("The pinned PR #3011 benchmark launcher changed")
    script = data.decode()
    marker = "python_overlays=()\n"
    script = once(script, marker, marker + """scheduler_engine=$(realpath -- "${TASK18_XLLM_PR3011_SCHEDULER_ENGINE:?}")
[[ "$runtime_profile" == pr3011 && -n "$pr3011_run_stage" && "$scheduler_engine" == "$pr3011_run_stage/xllm" ]]
[[ "$TASK18_XLLM_PR3011_SCHEDULER_SHA" =~ ^[0-9a-f]{64}$ && -x "$scheduler_engine" ]]
[[ $(sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1) == """ + BASE_ENGINE + """ ]]
[[ $(sha256sum "$scheduler_engine" | cut -d ' ' -f 1) == "$TASK18_XLLM_PR3011_SCHEDULER_SHA" ]]
python_overlays+=(-v "$scheduler_engine:$package/xllm/xllm:ro" -e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")
""")
    marker = 'mv -- "$run/models.json.next" "$run/models.json"\n'
    script = once(script, marker, marker + r"""active_scheduler_sha=$(docker exec "$name" sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1)
[[ "$active_scheduler_sha" == "$TASK18_XLLM_PR3011_SCHEDULER_SHA" ]]
printf '%s\n' "$active_scheduler_sha" >"$run/scheduler-engine.sha256"
printf '%s\n' "$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY" >"$run/exclusive-decode-opportunity.txt"
""")
    return script


if __name__ == "__main__":
    source, destination = (Path(value) for value in sys.argv[1:])
    script = prepare(source)
    with destination.open("x") as target:
        target.write(script)
