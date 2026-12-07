#!/usr/bin/env bash
set -euo pipefail
umask 077

control=$(realpath -- "$1")
stage=$(realpath -- "$2")
cd "$stage"
finish() { local status=$?; printf '%s\n' "$status" >archives.exit.next; mv -- archives.exit.next archives.exit; }
trap finish EXIT
trap 'exit 143' TERM

# The diagnostic holds this lock until service cleanup and model validation finish.
exec {profile_guard}<"$control/profile.lock"
flock -s -w 46500 "$profile_guard"
test "$(cat "$control/profile.exit")" = 0
run=$(realpath -- "$(cat "$control/active-diagnostic.path")")
root=$(realpath -- "$control/../..")
[[ "$run" == "$root/xllm-v41-acl-trial."* ]]
python3 - "$control/native-witness.json" "$run/decode-profile-capture.json" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

witness, capture = [Path(path).read_bytes() for path in sys.argv[1:]]
verified = json.loads(witness)
assert verified["capture_sha256"] == sha256(capture).hexdigest()
assert len(verified["ranks"]) == 16
Path("capture-binding.json").write_text(json.dumps({
    "capture_sha256": verified["capture_sha256"], "native_witness_sha256": sha256(witness).hexdigest(),
    "engine_sha256": verified["engine_sha256"], "dataset_sha256": verified["dataset_sha256"],
}, indent=2) + "\n")
PY
exec {profile_guard}<&-

for rank in 0 4; do
    capture=$(python3 - "$run/rank-$rank.log" <<'PY'
from pathlib import Path
import re
import sys

path, = set(re.findall(r"NPU profiling data flushed to: (\S+)\. Export with:",
                       Path(sys.argv[1]).read_text(errors="replace")))
print(path)
PY
    )
    capture=$(realpath -- "$capture")
    [[ "$capture" == "$run/profile/xllm_npu_"* ]]
    tar --exclude='*/sqlite' --exclude='*/mindstudio_profiler_output' -C "$capture" -cf - . |
        gzip -1 >"rank-$rank-raw.tar.gz.next"
    mv -- "rank-$rank-raw.tar.gz.next" "rank-$rank-raw.tar.gz"
done
sha256sum capture-binding.json rank-0-raw.tar.gz rank-4-raw.tar.gz >raw-archives.sha256
