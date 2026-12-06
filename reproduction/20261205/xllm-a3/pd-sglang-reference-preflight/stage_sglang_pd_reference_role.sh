#!/usr/bin/env bash
set -euo pipefail
umask 077

role_root=$(realpath -- "$1")
stage=$(realpath -- "$2")
role=$3
prefill_ip=$4
decode_ip=$5
attempt=$6
[[ "$role" == prefill || "$role" == decode ]]
[[ "$role_root" == */task-18-pd-"$role".* && "$stage" == "$role_root"/sglang-reference-preflight.* ]]
[[ "$attempt" =~ ^sglang[1-9][0-9]*$ ]]
cd -- "$stage"
finish() {
    local status=$?
    printf '%s\n' "$status" >preflight.exit.next
    mv -f -- preflight.exit.next preflight.exit
}
trap finish EXIT
trap 'exit 143' TERM

recipe="$role_root/recipe"
archive="$recipe/reproduction/20261128/width4-steady"
pd="$recipe/reproduction/20261129/1p1d"
runtime="$stage/runtime"
donor="$stage/pinned-donor"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
[[ -d "$donor" && -s "$archive/reproduce.py" && -s "$pd/sglang_pd.py" && ! -e "$runtime" ]]
read -r ip nic remote_ip < <(python3 verify_sglang_pd_reference.py endpoints "$role_root" "$role" "$prefill_ip" "$decode_ip")
ip route get "$remote_ip" from "$ip" >peer-route.txt
model=$(python3 verify_sglang_pd_reference.py model "$recipe" "${TASK18_PD_MODEL_STORE:-/data}" /opt)
printf '%s\n' "$model" >model.path

# The archive's SHA checks need the Python version in the pinned image. The
# preparation container has neither the Docker socket nor NPU devices.
docker run --rm --network none --runtime runc --cpus 2 --memory 6g \
    --mount "type=bind,src=$recipe,dst=$recipe,readonly" \
    --mount "type=bind,src=$stage,dst=$stage" \
    --mount "type=bind,src=$model,dst=$model,readonly" \
    --entrypoint bash "$image" -lc '
        set -e
        python3 "$1/reproduce.py" stage --engine sglang --runtime-root "$3" --model-path "$4" --skip-datasets
        python3 "$2/stage_verified_binaries.py" --source-runtime "$5" --target-runtime "$3"
    ' prepare "$archive" "$pd" "$runtime" "$model" "$donor"
if [[ "$role" == prefill ]]; then
    python3 verify_sglang_pd_reference.py datasets "$runtime" "$role_root/pd-client/datasets" >dataset-verification.json
fi

python3 "$pd/stage_mooncake.py" --runtime "$runtime"
patches="$runtime/mooncake-patch"
mkdir -- "$patches"
module=/sgl-workspace/sglang/python/sglang/srt
docker run --rm --network none --runtime runc --cpus 1 --memory 1g \
    --mount "type=bind,src=$patches,dst=/out" --entrypoint cp "$image" \
    "$module/distributed/device_communicators/mooncake_transfer_engine.py" /out/base.py
python3 "$pd/patch_mooncake_a3.py" --source "$patches/base.py" --output "$patches/mooncake_transfer_engine.py"
python3 "$pd/patch_a3_v41_pd_pool.py" --source "$runtime/compat/runtime/g31/a3_v41_pool_candidate.py" \
    --output "$patches/a3_v41_pool_candidate.py"
docker run --rm --network none --runtime runc --cpus 1 --memory 1g \
    --mount "type=bind,src=$patches,dst=/out" --entrypoint cp "$image" \
    "$module/disaggregation/mooncake/conn.py" /out/conn_base.py
python3 "$pd/patch_mooncake_segments.py" --source "$patches/conn_base.py" --output "$patches/conn_a3_segments.py"
python3 "$pd/patch_prefill_histogram_cache.py" --source "$runtime/continuation_G95_replica_model_fix_20261115/candidate/fuseep_dsv41.py" \
    --output "$patches/fuseep_prefill_cache.py"

route=()
if [[ "$role" == prefill ]]; then route=(--prefill-load-balance round_robin --prefill-bootstrap-port 19411); fi
python3 "$pd/sglang_pd.py" --recipe "$archive" --runtime "$runtime" --model "$model" \
    --role "$role" --ip "$ip" --prefill-ip "$prefill_ip" --nic "$nic" --attempt "$attempt" \
    --backend mooncake --mooncake-patch "$patches/mooncake_transfer_engine.py" \
    --a3-pd-pool-patch "$patches/a3_v41_pool_candidate.py" --plain-static-memory --disable-expandable-segments \
    --mooncake-segment-patch "$patches/conn_a3_segments.py" --prefill-fuseep-patch "$patches/fuseep_prefill_cache.py" \
    --decode-dp-size 4 --prefill-hccl-buffsize 512 "${route[@]}" >sglang-role-argv.json
python3 verify_sglang_pd_reference.py rendered "$stage" "$role" "$attempt" >role-preflight.json
