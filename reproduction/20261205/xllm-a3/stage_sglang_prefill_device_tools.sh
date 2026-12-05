#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
base=$(realpath -- "${1:?Staged SGLang trace tools are required}")
profiler=$(realpath -- "${2:?Inference-request-trace scripts directory is required}")
parent="$root/sglang-diagnostic-inputs"
[[ "$base" == "$parent/trace-tools" || "$base" == "$parent/following-batch-tools."* ]]
for name in scheduler.py sglang_scheduler_trace.py probe.py timeline.py brief.py vllm_step_evidence.py; do
  test -s "$base/$name"
done
[[ $(sha256sum "$profiler/profile_member.py" | cut -d ' ' -f 1) == 17798e30c8c27ac296ecb30626a6e953011af424a4a2624189148e9145f99e19 ]]
[[ $(sha256sum "$profiler/map_member_profile.py" | cut -d ' ' -f 1) == 41372f49d6dd694b2c0aff4aad430dd9dbcbeda4d79f9ac43f44f75fd0f21052 ]]

tools=$(mktemp -d "$parent/prefill-device-tools.XXXXXX")
cp -- "$base"/{scheduler,probe,timeline,brief,vllm_step_evidence}.py "$tools"
cp -- "$profiler"/{profile_member,map_member_profile,import_device,analyse_ascend_profile}.py "$tools"
patch --batch --forward --fuzz=0 --directory="$tools" -p1 <"$root/sglang-mixed-prefill-device-profile.patch" >&2
python3 "$tools/profile_member.py" "$base/sglang_scheduler_trace.py" "$tools/sglang_scheduler_trace.py" \
  >"$tools/profiled-collector.json"
PYTHONPATH="$tools" python3 -B -c 'import brief, map_member_profile'
python3 -m py_compile "$tools/scheduler.py"
printf '%s\n' "$tools"
