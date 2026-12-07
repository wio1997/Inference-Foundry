"""Overlay the relinked engine on the measured same-host launcher."""

import argparse
from hashlib import sha256
from pathlib import Path


REFERENCE = "27d1309d38b0d61ee8ad916386a76be31816057de6db3d9f29cd959e2b0d51bd"
ANCHOR = "python_overlays=()\n"


def prepare(raw):
    if sha256(raw).hexdigest() != REFERENCE or raw.decode().count(ANCHOR) != 1:
        raise ValueError("Expected the same-host xLLM launcher with explicit task root")
    return raw.decode().replace(ANCHOR, '''python_overlays=()
policy_engine="$driver/xllm"
policy_flag=${TASK18_XLLM_DECODE_AFTER_PREFILL:?Explicit scheduler setting required}
[[ "$policy_flag" == 0 || "$policy_flag" == 1 ]]
test "$acl_trial" = 1 && test "$local_acl_bench" = 1
printf '%s  %s\\n' 9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc \\
    "$package/xllm/xllm" "$(cat "$driver/engine.sha256")" "$policy_engine" | sha256sum --check --quiet
python_overlays+=(-v "$policy_engine:$package/xllm/xllm:ro" -e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$policy_flag")
''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        stream.write(prepare(args.source.read_bytes()))
