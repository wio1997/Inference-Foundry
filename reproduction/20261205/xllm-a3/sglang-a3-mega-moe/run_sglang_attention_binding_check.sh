#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
prepared=$(realpath -e -- "$2")
runtime=$(realpath -e -- "$3")
mode=${4:-cpu}
[[ "$mode" == cpu || "$mode" == device ]]
cd -- "$stage"
exec {guard}>attention.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >attention.exit.next
    mv -f -- attention.exit.next attention.exit
}
trap finish EXIT
sha256sum --check --strict upload.sha256
chmod a+r -- "$stage/check_sglang_attention_binding.py"
extension=/task/compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so
provider=/task/compat/vendor_strict_host_g2/op_api/lib/libsglang_v41_a3_opapi.so

printf 'waiting-for-torch-cann93-cpu-preflight\n' >attention.phase
pid=$(cat "$prepared/preflight.pid")
deadline=$((SECONDS + 2400))
until [[ -s "$prepared/preflight.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$prepared/preflight.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prepared/preflight.exit") == 0 ]]
read -r derived arch <"$prepared/candidate-image.txt"
[[ "$derived" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
baseline=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
lease=()
if [[ "$mode" == device ]]; then
    pool=$(realpath -e -- "$5")
    export TASK18_LEGACY_NPU_LOCK_DIR
    TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$6")
    source "$stage/acquire_910c_node.sh"
    acquire_910c_node "$pool" "$stage/device-ownership-before.txt" 0 full
    lease=(--privileged -e ASCEND_RT_VISIBLE_DEVICES=0
        -v /usr/local/dcmi:/usr/local/dcmi:ro
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

for variant in cann92 cann93; do
    image=$baseline
    toolkit=/usr/local/Ascend/cann-9.2.0
    mask=()
    if [[ "$variant" == cann93 ]]; then
        image=$derived
        toolkit=/usr/local/Ascend/cann-9.3.0.P256
        mask=(--tmpfs /usr/local/Ascend/cann-9.2.0:ro)
    fi
    printf 'checking-%s-attention-binding\n' "$variant" >attention.phase
    timeout --kill-after=10 120 docker run --rm --runtime runc --network none --cpus 2 --memory 12g \
        --label task=TASK-18 --user 0:0 --cap-drop ALL --security-opt no-new-privileges "${mask[@]}" "${lease[@]}" \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v "$runtime:/task:ro" -v "$stage/check_sglang_attention_binding.py:/check.py:ro" \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e "SGLANG_V41_CANDIDATE_EXTENSION=$extension" -e "SGLANG_V41_A3_OPAPI_LIBRARY=$provider" \
        --entrypoint /bin/bash "$image" -c '
            set -e
            source "$1/set_env.sh"
            export ASCEND_CUSTOM_OPP_PATH=/task/compat/vendor_strict_host_g2:${ASCEND_CUSTOM_OPP_PATH:-}
            export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
            if [[ "$2" == cpu ]]; then export ASCEND_VISIBLE_DEVICES=void; fi
            exec python3 -B /check.py "$2"
        ' sglang-attention "$toolkit" "$mode" >"$variant.stdout" 2>"$variant.log"
done
python3 -B - <<'PY'
import json
from pathlib import Path

def read_result(name):
    # The driver can append its console-log warning while the process exits.
    data, _ = json.JSONDecoder().raw_decode(Path(f"{name}.stdout").read_text().lstrip())
    Path(f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


baseline, candidate = (read_result(name) for name in ("cann92", "cann93"))
for key in ("extension_sha256", "provider_sha256", "descriptor_owner", "schemas", "donor_owners"):
    if baseline[key] != candidate[key]:
        raise ValueError(f"Attention ABI differs: {key}")
assert baseline["toolkit"] != candidate["toolkit"]
if baseline.get("device_outputs") != candidate.get("device_outputs"):
    raise ValueError("QLI or SparseMLA device output differs across toolkits")
PY
printf 'attention-registration-and-symbols-verified\n' >attention.phase
