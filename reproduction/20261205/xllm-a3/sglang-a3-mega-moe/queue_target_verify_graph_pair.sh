#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
prior=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
[[ "$job" != "$prior" ]]
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet upload.sha256
order=${TASK18_MEGA_MOE_ARM_ORDER:-native-first}
[[ "$order" == native-first || "$order" == candidate-first ]]
profile=${TASK18_MEGA_MOE_PROFILE:-32768}
[[ "$profile" =~ ^(32768|65536|131072|262144)$ ]]
profile_label="cold$((profile / 1024))"
printf '%s\n' "$order" >arm-order
printf '%s\n' "$profile" >input-profile
mhc_seed=${TASK18_MHC_POST_HOST_SEED:-}
mhc_files=(build.ninja mhc_post.o mhc_post.so .ninja_deps .ninja_log)
mhc_relative=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
if [[ -n "$mhc_seed" ]]; then
    mhc_seed=$(realpath -- "$mhc_seed")
    cat >mhc-host-seed.sha256 <<'EOF'
d77943ed673e7cc470a448626b8ca0e07b393b3f49066d582d397f7cb715ea79  build.ninja
dcc85efbc521e1716fb8ab453a947e6e1f0db7857dedcf0b758363854e33cf61  mhc_post.o
f0110a258518ddc70916c056b50b917c28b33f423afe71767e2a5b1e4e320d97  mhc_post.so
11fbc2ed9193bff4ff75559090b44defcaa423e3c83cefa449c84fba88810448  .ninja_deps
53a1a47da8eb208a7ba08cf92806ae87e2443a8f8381d453a1929e4c266ad98a  .ninja_log
EOF
    (cd -- "$mhc_seed" && test ! -e lock && sha256sum --check --strict --quiet "$job/mhc-host-seed.sha256")
fi
printf 'waiting-for-prior-pair\n' >queue.phase
deadline=$((SECONDS+7200))
until [[ -s "$prior/pair.exit" ]]; do
    predecessor=$(cat "$prior/pair.pid")
    kill -0 "$predecessor" 2>/dev/null || [[ -s "$prior/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$prior/pair.exit") == 0 ]]

printf 'staging-%s-pair\n' "$profile_label" >queue.phase
prior_control=$(realpath -- "$(cat "$prior/control.path")")
[[ "$prior_control" == "$prior/"* ]]
relocator="$prior_control/relocate_sglang_bounded_replay.py"
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $prior/payload.tar.gz" \
    "65ec0e5faf83ed6b67393b77342be204dd472a15371885b5a89e8d1e0d7f2d28  $prior/support.tar.gz" \
    "70edab4268aa829e8580afc27b513bbd173c32ed165394f069a91639d6fa4b38  $relocator" |
    sha256sum --check --strict --quiet
mkdir support
tar --no-same-owner --touch -xzf "$prior/support.tar.gz" -C support
(cd -- "$model" && sha256sum --check --strict --quiet "$job/support/peer-support/model-controls.sha256")
python3 -B - "$model" <<'PY'
import json
from pathlib import Path
import sys

model = Path(sys.argv[1])
mapping = json.loads((model / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
shards = set(mapping.values())
assert len(shards) == 142 and all((model / name).is_file() for name in shards)
PY

control=$(mktemp -d "$job/control.XXXXXX")
candidate=$(mktemp -d "$job/candidate.XXXXXX")
for stage in "$control" "$candidate"; do
    tar --no-same-owner --touch -xzf "$prior/payload.tar.gz" -C "$stage"
    (cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
    test ! -e "$stage/runtime/baseline/sglang/server.log"
    cp -- "$relocator" "$stage/relocate_sglang_bounded_replay.py"
    python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" --model-root "$model" \
        --model-controls "$job/support/peer-support/model-controls.sha256" >"$stage/relocation.json"
    cp -a support/peer-support support/smoke-reference support/run_sglang_a3_tail_formal.sh "$stage/"
    if [[ -n "$mhc_seed" ]]; then
        extension="$stage/$mhc_relative"
        mkdir -p "$extension"
        for file in "${mhc_files[@]}"; do
            [[ ! -e "$extension/$file" ]]
            cp -a -- "$mhc_seed/$file" "$extension/$file"
        done
        (cd -- "$extension" && sha256sum --check --strict --quiet "$job/mhc-host-seed.sha256")
    fi
done
python3 -B bind_target_verify_graph_pair.py stage "$control" "$candidate" "$job/graph-overlay" >launch-contrast.json
for stage in "$control" "$candidate"; do
    (
        cd -- "$stage"
        { awk '{print $2}' ../support/inputs.sha256; printf '%s\n' runtime/assets-state.json launch.sh launch-review.json; } |
            sort -u | xargs sha256sum >inputs.sha256
        if [[ -n "$mhc_seed" ]]; then
            printf "%s\n" "${mhc_files[@]/#/$mhc_relative/}" | xargs sha256sum >>inputs.sha256
        fi
        bash -n launch.sh
        python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
            --model-path "$model" --profiles "$profile" >"aisbench-$profile_label-command-plan.json"
    )
done

cp support/independent-sqlite.R5CPCz/export_sglang_receipt.py .
python3 -B - "$prior/run_same_host_interval_pair.sh" "$order" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
start = source.index("python3 -B - \"$control\" \"$candidate\" <<'PY'\n")
end = source.index("\nPY\n\nrun_arm()", start) + len("\nPY")
check = ('python3 -B "$pair/bind_target_verify_graph_pair.py" verify "$control" "$candidate" '
         '"$pair/graph-overlay" >"$pair/launch-contrast-live.json"')
source = source[:start] + check + source[end:]
start = source.index("printf 'running-%s-interval-1\\n'")
end = source.index("printf 'both-%s-arms-independently-verified\\n'", start)
arms = (("control", "native-provider"), ("candidate", "scoped-mega-moe"))
if sys.argv[2] == "candidate-first":
    arms = arms[::-1]
commands = [
    f"""printf 'running-%s-{label}\\n' "$profile_label" >pair.phase
run_arm "${arm}" ''
"""
    for arm, label in arms
]
Path("run_target_verify_graph_pair.sh").write_text(source[:start] + "".join(commands) + source[end:])
PY
bash -n run_target_verify_graph_pair.sh
sha256sum run_target_verify_graph_pair.sh bind_target_verify_graph_pair.py prepare_target_verify_graph_mega_moe.py \
    export_sglang_receipt.py arm-order input-profile graph-overlay/* "$control/inputs.sha256" "$candidate/inputs.sha256" >pair-inputs.sha256
if [[ -n "$mhc_seed" ]]; then
    sha256sum mhc-host-seed.sha256 >>pair-inputs.sha256
fi
printf '%s\n' "$control" >control.path
printf '%s\n' "$candidate" >candidate.path

source "$control/acquire_910c_node.sh"
printf 'waiting-for-idle-eight-card-host\n' >queue.phase
deadline=$((SECONDS+2700))
until timeout 10 npu-smi info >npu-prelaunch.txt && task18_910c_node_idle npu-prelaunch.txt 16384; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
printf 'running-%s-provider-pair\n' "$profile_label" >queue.phase
TASK18_PAIR_CLEAN_START=1 bash run_target_verify_graph_pair.sh "$job" "$control" "$candidate" "$pool" "$legacy" \
    "$profile" >pair-controller.log 2>&1 &
pair_pid=$!
printf '%s\n' "$pair_pid" >pair.pid
wait "$pair_pid"
[[ $(cat pair.exit) == 0 ]]
printf '%s-provider-pair-complete\n' "$profile_label" >queue.phase
