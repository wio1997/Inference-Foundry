#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
prepared=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
mode=${6:-observe}
case "$mode" in observe|routed-verify|shared-verify|native-routed|native-shared) ;; *) exit 64 ;; esac
formal_profile=${10:-}
case "$formal_profile" in ''|32768|65536|131072|262144) ;; *) exit 64 ;; esac
cd "$stage"
exec {guard}>smoke.lock
flock -n "$guard"
name="task18-sglang-cann93-model-${stage##*.}"
image=
finish() {
    local status=$?
    if [[ -n "$image" && $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 30 "$name" >/dev/null 2>&1 || true
        docker logs "$name" >docker.log 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >smoke.exit.next
    mv -f smoke.exit.next smoke.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
if [[ "$mode" == native-shared && -n "${SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS:-}" ]]; then
    printf '%s\n' '6a8786f25310cb7cae3bbaae9b0303144320ba4396bff22f66c90e15050de661  sglang_shared_mega_moe.py' |
        sha256sum --check --strict
fi
[[ $(cat "$reference/formal.exit") == 0 && $(cat "$prepared/preflight.exit") == 0 ]]
read -r image arch <"$prepared/candidate-image.txt"
[[ "$image" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
reference_launch=$(sha256sum "$reference/launch.sh" | cut -d ' ' -f1)
case "$reference_launch" in
    7267c3b4b8db1c9aad6e773088798b6adbe5d986a3fb3219980be4657e67fd92)
        reference_inputs=cfb52895212cac5bcf38de5eb6db13c4fc32a8ec0e6034b9f9eca59134165bbc
        ;;
    27a1a3262e3738ce7805b4b56ef585dec503c1669756dcc2372a5f64e7e72379)
        reference_inputs=5c39b1ecd845887074651b9b096aa03aacf52cf30a67efc93683b86927dd2494
        ;;
    *) exit 65 ;;
esac
printf '%s\n' \
    "$reference_launch  $reference/launch.sh" \
    "$reference_inputs  $reference/inputs.sha256" \
    "e3d3b6757ecc179d66ccba33e25b97d38262fb0c13d7d52c5f83a0257ec3303a  $reference/probe_deepinfer_head32_quality.py" |
    sha256sum --check --strict
(cd "$reference" && sha256sum --check --strict --quiet inputs.sha256)
cp -a --reflink=auto "$reference"/{runtime,overlay,external-inputs,peer-support,probe_deepinfer_head32_quality.py} .
while read -r _ file; do
    if [[ ! -f "$stage/$file" ]]; then
        mkdir -p -- "$(dirname -- "$stage/$file")"
        cp -p -- "$reference/$file" "$stage/$file"
    fi
done <"$reference/inputs.sha256"
(cd "$stage" && sha256sum --check --strict --quiet "$reference/inputs.sha256")
cp -p inspect_shared_model.py probe_deepinfer_head32_quality.py overlay/
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd "$model" && sha256sum --check --strict --quiet "$stage/peer-support/model-controls.sha256")
if [[ "$mode" == native-* ]]; then
    geometry=$(realpath -e -- "${7:?Expected the native EP16 geometry receipt}")
    [[ $(cat "$geometry/geometry.exit") == 0 ]]
    python3 -B - "$geometry/probe.jsonl" <<'PY'
import json
from pathlib import Path
import re
import sys

raw = Path(sys.argv[1]).read_text()
rows = [json.loads(match) for match in re.findall(r'\{"model_path"[^}]+\}', raw)]
expected = {(kind, size, rank) for kind, size in (
    ("target", 20), ("target", 2048), ("dspark", 4), ("dspark", 20),
) for rank in range(16)}
assert len(rows) == len(expected)
assert {(row["model_path"], row["rows"], row["rank"]) for row in rows} == expected
assert all(row["expert_counts_match"] for row in rows)
PY
    kernel=$(realpath -e -- "${9:?Expected the RoPE, mHC, and routing kernel receipt}")
    printf 'waiting-for-cann93-model-kernel-check\n' >smoke.phase
    kernel_pid=$(cat "$kernel/kernel.pid")
    deadline=$((SECONDS + 900))
    until [[ -s "$kernel/kernel.exit" ]]; do
        kill -0 "$kernel_pid" 2>/dev/null || [[ -s "$kernel/kernel.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 10
    done
    [[ $(cat "$kernel/kernel.exit") == 0 ]]
    python3 -B prepare_cann93_model_kernel_dispatch.py runtime/compat/runtime/g31/sdk sdk93
    cp -p sdk93/{inplace_partial_rotary_mul,mhc_post_dpskv4,moe_gating_top_k}.py runtime/compat/runtime/g31/sdk/
    if [[ -n "$formal_profile" ]]; then
        legacy_sinkhorn=runtime/continuation_G133_fixed_sampling_256K_20261116/candidate/sglang_mhc_vendor112.py
        printf '%s  %s\n' 24dfaf43050a073a51783804f4c8331987d41a51a8c49c8dc59be79b18e4db88 "$legacy_sinkhorn" |
            sha256sum --check --strict
        cp -p sglang_cann93_prefill_sinkhorn.py "$legacy_sinkhorn"
    fi
    if [[ "$mode" == native-shared ]]; then
        prior=$(realpath -e -- "${8:?Expected the native routed model control}")
        printf 'waiting-for-native-routed-model-control\n' >smoke.phase
        if [[ ! -s "$prior/smoke.exit" ]]; then
            prior_pid=$(cat "$prior/smoke.pid" 2>/dev/null) || [[ -s "$prior/smoke.exit" ]] || exit 76
            deadline=$((SECONDS + 3600))
            until [[ -s "$prior/smoke.exit" ]]; do
                kill -0 "$prior_pid" 2>/dev/null || [[ -s "$prior/smoke.exit" ]] || exit 76
                ((SECONDS < deadline)) || exit 75
                sleep 20
            done
        fi
        [[ $(cat "$prior/smoke.exit") == 0 ]]
    fi
elif [[ "$mode" != observe ]]; then
    predecessor=$(realpath -e -- "${7:?Expected the whole-model CANN 9.3 startup control}")
    printf 'waiting-for-cann93-model-control\n' >smoke.phase
    predecessor_pid=$(cat "$predecessor/smoke.pid")
    deadline=$((SECONDS + 3600))
    until [[ -s "$predecessor/smoke.exit" ]]; do
        kill -0 "$predecessor_pid" 2>/dev/null || [[ -s "$predecessor/smoke.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    [[ $(cat "$predecessor/smoke.exit") == 0 ]]
fi
if [[ "$mode" != observe ]]; then
    printf '%s\n' \
        'cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501  decode_cuda_graph_runner.py' \
        'c9878561432789c6d0bfc5e21b8720a0a7c3d27715cfe5f1424d42ec5661951e  fuseep_dsv41.py' |
        sha256sum --check --strict
    cp -p fuseep_dsv41.py external-inputs/0-fuseep_dsv41.py
fi
if [[ "$mode" == shared-verify || "$mode" == native-* ]]; then
    docker run --rm --runtime runc --network none --entrypoint cat \
        sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
        /sgl-workspace/sglang/python/sglang/srt/models/deepseek_v2.py >original_deepseek_v2.py
    python3 -B prepare_sglang_shared_mega_moe.py external-inputs/2-sglang_mega_moe_routed.py \
        original_deepseek_v2.py generated-shared
    cp -p generated-shared/sglang_mega_moe_routed.py external-inputs/2-sglang_mega_moe_routed.py
    cp -p sglang_shared_mega_moe.py overlay/
fi
if [[ "$mode" == native-* ]]; then
    cp -p sglang_full_native_mega_moe.py sglang_cann93_partial_rotary.py overlay/
fi
if [[ "$mode" == native-shared && -n "${SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS:-}" ]]; then
    # Attention TP4 requires an aligned extent. A single live verify request
    # uses five rows in an eight-row compact graph. Keep the original 20-row tier.
    python3 -B prepare_compact_verify_grid.py decode_cuda_graph_runner.py decode_cuda_graph_runner.compact.py --singleton-only
    mv -f -- decode_cuda_graph_runner.compact.py decode_cuda_graph_runner.py
    python3 -B prepare_ragged_verify_metadata.py \
        runtime/compat/runtime/g31/native/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
    docker run --rm --runtime runc --network none --entrypoint cat \
        sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517 \
        /sgl-workspace/sglang/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py >original_dspark_verify_window.py
    python3 -B prepare_ragged_verify_window.py original_dspark_verify_window.py dspark_verify_window.py
fi
if [[ -n "$formal_profile" ]]; then
    printf '%s\n' '31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  export_sglang_receipt.py' |
        sha256sum --check --strict
    formal_args=()
    if [[ "$mode" == native-* ]]; then
        formal_args+=(--prefill-sinkhorn)
    fi
    python3 -B prepare_cann93_formal_stage.py "$stage" "$image" "${formal_args[@]}"
fi
python3 -B - "$reference" "$stage" "$name" "$image" "$mode" "$formal_profile" <<'PY' >launch-review.json
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import sys

old, stage = map(Path, sys.argv[1:3])
name, image, mode, formal_profile = sys.argv[3:]
minimum_shared_rows = os.environ.get("SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS")
if minimum_shared_rows is not None and (not minimum_shared_rows.isascii()
        or not minimum_shared_rows.isdecimal() or not 1 <= int(minimum_shared_rows) <= 20):
    raise ValueError("Invalid Shared Verify minimum row configuration")
args = shlex.split((old / "launch.sh").read_text())
assert args[:2] == ["docker", "run"] and " --enable-decoder-swa-bounded-replay" in args[-1]
base = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
assert args.count(base) == 1
args = [part.replace(str(old), str(stage)) for part in args]
args[args.index(base)] = image
args[args.index("--name") + 1] = name
run_label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
args[run_label] = "task18.run=" + name
old_toolkit, new_toolkit = "/usr/local/Ascend/cann-9.2.0", "/usr/local/Ascend/cann-9.3.0.P256"
assert args[-1].count(old_toolkit) == 3
args[-1] = args[-1].replace(old_toolkit, new_toolkit)
interval = os.environ.get("TASK18_CANN93_PREFILL_DECODE_INTERVAL")
if interval is not None:
    if not interval.isascii() or not interval.isdecimal() or int(interval) < 1:
        raise ValueError("Expected a positive Prefill/Decode interval")
    original_interval = "--prefill-decode-interval 1 "
    if args[-1].count(original_interval) != 1:
        raise ValueError("The formal launch did not contain the pinned interval")
    args[-1] = args[-1].replace(original_interval, f"--prefill-decode-interval {interval} ", 1)
token_capacity = os.environ.get("TASK18_CANN93_MAX_TOTAL_TOKENS")
if token_capacity is not None:
    if formal_profile != "32768" or not token_capacity.isascii() or not token_capacity.isdecimal():
        raise ValueError("Token capacity override requires the frozen cold 32K workload")
    if not 16 * (32768 + 1024) <= int(token_capacity) <= 1100000:
        raise ValueError("Token capacity must cover all 16 cold 32K requests and their outputs")
    original_capacity = "--max-total-tokens 1100000 "
    if args[-1].count(original_capacity) != 1:
        raise ValueError("The formal launch did not contain the pinned token capacity")
    args[-1] = args[-1].replace(original_capacity, f"--max-total-tokens {token_capacity} ", 1)
opp = "export ASCEND_CUSTOM_OPP_PATH=/task/compat/vendor_strict_host_g2:"
assert args[-1].count(opp) == 1
if not mode.startswith("native-"):
    args[-1] = args[-1].replace(
        opp, "export ASCEND_CUSTOM_OPP_PATH=$SGLANG_DSV41_FUSED_MOE_PROVIDER:/task/compat/vendor_strict_host_g2:", 1
    )
overlay = stage / "external-inputs/1-a3_fuseep_startup.py"
raw = overlay.read_bytes()
assert sha256(raw).hexdigest() == "1edf0efd4debd22d7ffba9fb9210a38a7d9814730383d0a0e5fe3e0090288789"
anchor = "            out = forward_fuseep_dsv41(layer, x, StandardTopKOutput(weights, ids, None))\n"
source = raw.decode()
assert source.count(anchor) == 1
source = source.replace(anchor, """            from inspect_shared_model import inspect_shared_model
            inspect_shared_model(model_runner.model)
            import torch.distributed as dist
            from sglang.srt.runtime_context import get_parallel
            group = get_parallel().moe_ep_group.device_group
            ready = torch.ones(1, dtype=torch.int32, device=device)
            dist.all_reduce(ready, group=group)
            assert ready.item() == group.size() == 16
            limit_key = 'SGLANG_DSV41_FUSED_MOE_MAX_RECV_TOKENS'
            configured_limit = os.environ[limit_key]
            # All 16 senders route six experts for each of their 24 warm-up rows.
            # This bound applies to the startup fixture, not to real model batches.
            os.environ[limit_key] = str(group.size() * x.shape[0] * ids.shape[1])
            try:
                out = forward_fuseep_dsv41(layer, x, StandardTopKOutput(weights, ids, None))
            finally:
                os.environ[limit_key] = configured_limit
""", 1)
if mode == "shared-verify":
    routed = "                prepare_routed_experts(target_layers, x, StandardTopKOutput(weights, ids, None), out)\n"
    assert source.count(routed) == 1
    source = source.replace(routed, routed + """                from sglang_shared_mega_moe import prepare_shared_verify_experts
                prepare_shared_verify_experts(model_runner.model, x, StandardTopKOutput(weights, ids, None))
""", 1)
if mode.startswith("native-"):
    source = """from inspect_shared_model import inspect_shared_model
from sglang_full_native_mega_moe import prepare_full_native_experts


def initialize_before_private_metadata(model_runner):
    if getattr(model_runner.model, "_task18_native_moe_initialized", False):
        return
    is_draft = getattr(model_runner, "is_draft_worker", False)
    if not is_draft:
        inspect_shared_model(model_runner.model)
    hidden, topk = prepare_full_native_experts(model_runner.model, is_draft=is_draft)
"""
    if mode == "native-shared":
        source += """    if not is_draft:
        from sglang_shared_mega_moe import prepare_shared_verify_experts
        prepare_shared_verify_experts(model_runner.model, hidden, topk)
"""
    source += "    model_runner.model._task18_native_moe_initialized = True\n"
    fuseep = stage / "external-inputs/0-fuseep_dsv41.py"
    body = fuseep.read_text()
    entry = '    routed_mega_moe = getattr(layer, "task18_routed_mega_moe", None)\n'
    assert body.count(entry) == 1
    body = body.replace(entry, """    native = getattr(layer, "task18_full_native_mega_moe", None)
    if native is None:
        raise RuntimeError("Native FuseEP layer reached dispatch before binding")
    return native(hidden_states, topk_output, dispatch_rows=native.batch_dispatch_rows())
""", 1)
    # The generated whole-native module must not retain a callable legacy dispatch.
    cutoff = body.index("    if routed_mega_moe is not None:", body.index("def forward_fuseep_dsv41("))
    body = body[:cutoff]
    if mode == "native-shared" and minimum_shared_rows is not None:
        # Select the scoped variant by its captured logical bucket while
        # leaving the common EP dispatch geometry unchanged.
        signature = "def target_verify_graph_mega_moe():\n    token = _in_target_verify_graph.set(True)\n"
        assert body.count(signature) == 1
        body = body.replace(signature,
            "def target_verify_graph_mega_moe(rows=None):\n"
            "    token = _in_target_verify_graph.set(True if rows is None else rows)\n", 1)
        runner = stage / "decode_cuda_graph_runner.py"
        graph_code = runner.read_text()
        old_call = "moe_scope = target_verify_graph_mega_moe()"
        assert graph_code.count(old_call) == 1
        graph_code = graph_code.replace(old_call, "moe_scope = target_verify_graph_mega_moe(num_tokens)", 1)
        compile(graph_code, str(runner), "exec")
        runner.write_text(graph_code)
    compile(body, str(fuseep), "exec")
    fuseep.write_text(body)
compile(source, str(overlay), "exec")
overlay.write_text(source)
output = (stage / "runtime" if formal_profile else stage) / "cann93-output"
output.mkdir()
for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME"):
    at, = (i for i, value in enumerate(args) if value.startswith(key + "="))
    (output / key.lower()).mkdir()
    args[at] = f"{key}=/cann93-output/{key.lower()}"
for key in ("SGLANG_G48_VALIDATE_DIR", "SGLANG_G95_ROUTE_CAPTURE_DIR", "SGLANG_QLI_LOCAL_WARM_VALIDATION"):
    for at, value in enumerate(args):
        if value.startswith(key + "=") and not (formal_profile and key == "SGLANG_QLI_LOCAL_WARM_VALIDATION"):
            (output / key.lower()).mkdir(exist_ok=True)
            args[at] = f"{key}=/cann93-output/{key.lower()}"
mapping, = (i for i, value in enumerate(args) if value.startswith("SGLANG_G95_MAPPING_AUDIT_PLAN="))
plan_path = Path(args[mapping].split("=", 1)[1]).relative_to("/task")
plan = json.loads((stage / "runtime" / plan_path).read_bytes())
plan["output_dir"] = "/task/sglang_penalty133/mapping_audit" if formal_profile else "/cann93-output/mapping-audit"
(output / "mapping-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
args[mapping] = "SGLANG_G95_MAPPING_AUDIT_PLAN=/cann93-output/mapping-plan.json"
at = args.index("--entrypoint")
args[at:at] = [
    "--tmpfs", old_toolkit + ":ro",
    "-v", f"{output}:/cann93-output",
]
if mode != "observe":
    args[args.index("SGLANG_DSV41_ROUTED_MEGA_MOE=0")] = "SGLANG_DSV41_ROUTED_MEGA_MOE=1"
    at = args.index("--entrypoint")
    args[at:at] = [
        "-e", "SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1",
        "-v", f"{stage}/decode_cuda_graph_runner.py:"
        "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:ro",
    ]
if mode in ("shared-verify", "native-shared"):
    at = args.index("--entrypoint")
    args[at:at] = [
        "-v", f"{stage}/generated-shared/deepseek_v2.py:/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v2.py:ro",
    ]
    if mode == "native-shared" and minimum_shared_rows is not None:
        args[at:at] = [
            "-e", f"SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS={minimum_shared_rows}",
            "-e", "SGLANG_RAGGED_VERIFY_MODE=compact",
            "-v", f"{stage}/dspark_verify_window.py:"
            "/sgl-workspace/sglang/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py:ro",
        ]
audit_dirs = () if formal_profile else ("integration", "projection_hits", "smallHC_hits", "empty_sparse_hits", "vendor_hits")
for audit in audit_dirs:
    destination = Path("sglang_penalty133") / audit
    assert (stage / "runtime" / destination).is_dir()
    fresh = output / destination
    fresh.mkdir(parents=True)
    at = args.index("--entrypoint")
    args[at:at] = ["-v", f"{fresh}:/task/{destination}"]
for i in range(1, len(args)):
    if args[i - 1] == "-v":
        mount, _, destination = args[i].partition(":")
        if not Path(mount).exists():
            raise ValueError(f"Missing launch mount {destination}")
launch = shlex.join(args) + "\n"
(stage / "launch.sh").write_text(launch)
print(json.dumps({
    "image": image, "mode": mode, "baseline_launch_sha256": sha256((old / "launch.sh").read_bytes()).hexdigest(),
    "formal_profile": int(formal_profile) if formal_profile else None,
    "token_capacity_override": int(token_capacity) if token_capacity is not None else None,
    "candidate_launch_sha256": sha256(launch.encode()).hexdigest(),
    "startup_overlay_sha256": sha256(source.encode()).hexdigest(),
}, indent=2))
PY
bash -n launch.sh
if [[ -n "$formal_profile" && -n "${TASK18_CANN93_TRITON_SEED:-}" ]]; then
    seed=$(realpath -e -- "$TASK18_CANN93_TRITON_SEED")
    python3 -B seed_cann93_triton_warmup.py "$seed" install "$stage/runtime" "$image" "$formal_profile"
    sha256sum "$seed/manifest.json" | cut -d ' ' -f1 >warmup-triton-seed.sha256
fi
printf '%s\n' "$name" >name
printf 'acquiring-full-node\n' >smoke.phase
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/device-ownership-before.txt" 1200 full
[[ -z $(ss -Hl 'sport = :18167') ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

printf 'starting-cann93-model\n' >smoke.phase
bash launch.sh >server.log 2>&1 &
pid=$!
deadline=$((SECONDS + 1800))
until curl --fail --silent --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >health.txt; do
    kill -0 "$pid" && ((SECONDS < deadline)) || exit 76
    sleep 15
done
grep -F TASK18_SHARED_MODEL_LAYOUT server.log >shared-model-layout.jsonl
if [[ "$mode" == native-* ]]; then
    grep -F TASK18_CANN93_NATIVE_ROUTED_READY server.log >native-routing-readiness.log
    [[ $(grep -c 'draft=True' native-routing-readiness.log) == 16 ]]
    [[ $(grep -c 'draft=False' native-routing-readiness.log) == 16 ]]
fi
if [[ "$mode" == shared-verify || "$mode" == native-shared ]]; then
    grep -F TASK18_SHARED_MEGA_MOE_READY server.log >shared-mega-moe-readiness.log
    [[ $(wc -l <shared-mega-moe-readiness.log) == 16 ]]
    if [[ -n "$formal_profile" ]]; then
        grep -F TASK18_SHARED_VERIFY_CAPTURE_SELECTED server.log >shared-verify-capture.log
        [[ $(wc -l <shared-verify-capture.log) == 16 ]]
        if [[ ${SGLANG_TASK18_SHARED_VERIFY_MIN_ROWS:-1} -gt 5 ]]; then
            grep -F TASK18_SHARED_VERIFY_CAPTURE_FALLBACK server.log >shared-verify-fallback.log
            [[ $(wc -l <shared-verify-fallback.log) == 16 ]]
        fi
    fi
fi
if [[ -n "$formal_profile" ]]; then
    printf 'cold-%s-aisbench\n' "$formal_profile" >smoke.phase
    timeout --kill-after=40 4500 python3 -B runtime/run_benchmark.py --engine sglang \
        --runtime-root "$stage/runtime" --model-path "$model" --server-container "$name" \
        --benchmark-lock "$stage/aisbench.lock" --profiles "$formal_profile" --execute >aisbench.log 2>&1
    if [[ "$mode" == native-* ]]; then
        grep -F TASK18_CANN93_PREFILL_SINKHORN server.log >prefill-sinkhorn-readiness.log
    fi
    printf 'cold-%s-fixed-answers\n' "$formal_profile" >smoke.phase
    timeout --kill-after=20 1500 docker exec -i -e no_proxy=127.0.0.1,localhost "$name" \
        python3 -B - a3-bounded-replay --input-tokens "$formal_profile" --url http://127.0.0.1:18167/v1/completions \
        <probe_deepinfer_head32_quality.py >"fixed-answer-$formal_profile.json"
    python3 -B - "fixed-answer-$formal_profile.json" "$formal_profile" <<'PY'
import json
from pathlib import Path
import sys

receipt = json.loads(Path(sys.argv[1]).read_bytes())
assert receipt["input_tokens"] == int(sys.argv[2])
assert len(receipt["cases"]) == 16 and len(receipt["short_controls"]) == 2
assert all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in receipt[group])
PY
    report=$(find runtime/results/sglang -name accepted_phases.json -newer launch.sh -printf '%h\n' -quit)
    test -n "$report"
    python3 -B export_sglang_receipt.py "$report" --reference-tools runtime \
        --profiles "$formal_profile" >formal-independent.json
    printf 'cann93-formal-and-fixed-answers-verified\n' >smoke.phase
    exit 0
fi
timeout --kill-after=10 240 docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - >short-controls.json <<'PY'
import json
from runpy import run_path
from tokenizers import Tokenizer

fixtures = run_path("/tail-code/probe_deepinfer_head32_quality.py")
tokenizer = Tokenizer.from_file("/model/tokenizer.json")
results = fixtures["evaluate"](
    fixtures["short_controls"](tokenizer), "http://127.0.0.1:18167/v1/completions"
)
assert len(results) == 2 and all(case["exact_rendered_answer"] for case in results)
print(json.dumps(results, indent=2))
PY
printf 'cann93-model-short-controls-verified\n' >smoke.phase
