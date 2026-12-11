#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
stage=$(realpath -e "$2")
baseline_runner=$(realpath -e "$3")
model=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
engram=$(realpath -e "$7")
seed_run=$(realpath -e "$8")
prior_case=$(realpath -e "$9")
[[ "$stage" == "$root/pr3011-cold-tier."* && $(dirname "$baseline_runner") == "$root" ]]
[[ $(cat "$prior_case/tier.exit") == 1 ]]
prior_run=$(realpath -e "$(cat "$prior_case/run.path")")
[[ "$prior_run" == "$root/xllm-a3-pr3011-run."* ]]
[[ $(sha256sum "$prior_run/rank-4.log" | cut -d' ' -f1) == acb99bd96b744b4ef677e8063038d5c0008c39fe6f2678cb73316ad1a6621b84 ]]
cd "$stage"
exec {guard}>workspace-witness.lock
flock -n "$guard"
[[ ! -e workspace-witness.exit && ! -e run.path ]]
finish() {
  local status=$?
  printf '%s\n' "$status" >workspace-witness.exit.next
  mv -- workspace-witness.exit.next workspace-witness.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet witness-inputs.sha256
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
cann=/usr/local/Ascend/cann-9.3.0.P256/python/site-packages/cann_ops_transformer
mkdir original-provider
printf 'binding-original-cann-sources\n' >workspace-witness.phase
for src in common/aclnn_common.h csrc/mc2/mega_moe.cpp; do
  docker run --rm --runtime runc --network none --cpus 1 --entrypoint /bin/cat \
    "$image" "$cann/$src" >"original-provider/${src##*/}"
done
runner="$root/run-pinned-megamoe-workspace-${stage##*.}.sh"
python3 -B prepare_megamoe_workspace_witness.py original-provider/aclnn_common.h \
    original-provider/mega_moe.cpp instrumented-provider "$baseline_runner" "$runner" >workspace-witness-binding.json.next
mv -- workspace-witness-binding.json.next workspace-witness-binding.json
cp "$runner" run_xllm_cann93_bench.sh
sha256sum *.py *.sh >inputs.sha256
export TASK18_XLLM_MEGAMOE_WORKSPACE_DIR="$stage/instrumented-provider"
printf 'waiting-device-lease-or-running\n' >workspace-witness.phase
status=0
bash run_cold64_eager_cap_replay.sh "$root" "$stage" "$runner" "$model" "$pool" "$legacy" \
    "$engram" "$seed_run" 5905580032 1024 || status=$?
printf 'collecting-witness\n' >workspace-witness.phase
if [[ -s run.path ]]; then
  run=$(realpath -e "$(cat run.path)")
  [[ "$run" == "$root/xllm-a3-pr3011-run."* ]]
  python3 -B collect_megamoe_workspace_witness.py "$run" "$status" >workspace-witness-result.json.next
  mv -- workspace-witness-result.json.next workspace-witness-result.json
fi
printf 'complete\n' >workspace-witness.phase
exit "$status"
