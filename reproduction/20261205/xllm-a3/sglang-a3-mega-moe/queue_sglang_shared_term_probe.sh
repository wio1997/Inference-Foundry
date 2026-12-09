#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
previous=$2
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
provider=${5:-cann92}
[[ "$provider" == cann92 || "$provider" == cann93 || "$provider" == cann93-primary || "$provider" == cann93-sglang ]]
[[ "$provider" != cann93-primary && "$provider" != cann93-sglang || "$previous" != "-" ]]
cd -- "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict inputs.sha256
printf '%s\n' '982ce2e010d63154d7b94f0986aed6310ac9a170a7664bbaf5212608805bfa07  run_sglang_mega_moe.sh' |
    sha256sum --check --strict
if [[ "$provider" == cann93-sglang ]]; then
    model=$(realpath -e -- "${6:?Expected the W8A8 model directory}")
    test -s "$model/quant_model_weights.safetensors.index.json"
    previous=$(realpath -e -- "$previous")
    printf 'waiting-for-cann93-torch213-preflight\n' >queue.phase
    pid=$(cat "$previous/preflight.pid")
    deadline=$((SECONDS + 2400))
    until [[ -s "$previous/preflight.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$previous/preflight.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    [[ $(cat "$previous/preflight.exit") == 0 && -s "$previous/runtime-check.json" ]]
    read -r candidate_image candidate_arch <"$previous/candidate-image.txt"
    [[ "$candidate_image" =~ ^sha256:[a-f0-9]{64}$ && "$candidate_arch" == arm64 ]]
    if [[ -n ${7:-} ]]; then
        predecessor=$(realpath -e -- "$7")
        printf 'waiting-for-primary-deepinfer-cold128\n' >queue.phase
        pid=$(cat "$predecessor/pair.pid")
        deadline=$((SECONDS + 5400))
        until [[ -s "$predecessor/pair.exit" ]]; do
            kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
            ((SECONDS < deadline)) || exit 75
            sleep 30
        done
    fi
fi
python3 -B - "$provider" "${candidate_image:-}" "${model:-}" <<'PY'
from pathlib import Path
from shlex import quote
import sys

provider, candidate_image, model = sys.argv[1:]
original = Path("run_sglang_mega_moe.sh").read_text()
anchor = 'probe_sglang_mega_moe.py --world "$ranks"'
rendezvous = "torch.distributed.run --standalone --nnodes=1"
assert original.count(anchor) == original.count(rendezvous) == 1
launcher = original.replace(anchor, 'probe_sglang_shared_term.py --world "$ranks"')
launcher = launcher.replace(rendezvous, "torch.distributed.run --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29683")
if provider.startswith("cann93"):
    image = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
    env = "/usr/local/Ascend/cann-9.2.0/set_env.sh"
    assert launcher.count(image) == launcher.count(env) == 1
    launcher = launcher.replace(
        image, candidate_image or "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"
    )
    launcher = launcher.replace(env, "/usr/local/Ascend/cann/set_env.sh")
    launcher = launcher.replace('probe_sglang_shared_term.py --world "$ranks"',
                                'probe_sglang_shared_term.py --world "$ranks" --provider cann93')
if provider in ("cann93-primary", "cann93-sglang"):
    runtime = 'devices=(--runtime "$driver")'
    lease = "if ((ranks == 16)); then"
    assert launcher.count(runtime) == launcher.count(lease) == 1
    launcher = launcher.replace(runtime, 'devices=(--runtime "$driver" --privileged)')
    launcher = launcher.replace(lease, "if ((ranks >= 4)); then  # Reserve the node for privileged device access.")
if provider == "cann93-sglang":
    mount = '-v "$stage:/work"'
    assert launcher.count(mount) == 1
    launcher = launcher.replace(
        mount, f"{mount} --tmpfs /usr/local/Ascend/cann-9.2.0:ro -v {quote(model + ':/model:ro')}"
    )
    assert launcher.count("--provider cann93") == 1
    launcher = launcher.replace("--provider cann93", "--provider cann93 --model /model")
Path("launch.sh").write_text(launcher)
PY
bash -n launch.sh

if [[ "$previous" != "-" && "$provider" != cann93-sglang ]]; then
    previous=$(realpath -e -- "$previous")
    printf 'waiting-for-cold32-cross-cycle\n' >queue.phase
    pid=$(cat "$previous/queue.pid")
    deadline=$((SECONDS + 5400))
    until [[ -s "$previous/queue.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$previous/queue.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
    [[ $(cat "$previous/queue.exit") == 0 ]] || exit 77
fi
[[ -z $(ss -Htnl 'sport = :29683') ]] || exit 73
printf 'probing-shared-term-on-four-910c-ranks\n' >queue.phase
runtime=ascend
if [[ "$provider" == cann93* ]]; then
    runtime=runc
fi
bash launch.sh "$stage" "$pool" "$legacy" 0 1 "$runtime"
printf 'shared-term-probe-finished\n' >queue.phase
