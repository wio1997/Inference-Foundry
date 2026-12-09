#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
payload=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
mode=${6:-cold64-interval3}
previous=${7:-}
case "$mode" in
    cold64-interval3|cold64-megamoe15|cold64-total-requests|cold64-compact-grid)
        profile=65536
        reference_receipt_sha=917fd50bbba7baef3397ad2f0b46452fa2791d28ed228aa0c55f6acea207e397
        reference_launch_sha=bbd5b1ad9566db198269004207965138d20cbf9ab60c9445a8588fde5da0699d
        reference_inputs_sha=fcb1ae231af570f0e48e00f5d8524534a2fb9b325071f5f46ca6abc71ad7ae75
        fixed_answers_sha=bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057
        receipt="spare-cold64-scoped-megamoe-${mode#cold64-}-sqlite.json"
        ;;
    cold32-prefill24576|cold32-cross-cycle)
        profile=32768
        reference_receipt_sha=3f94858f32dcebba476f1949d82f76447c440a8921576a5884992196d97f94f3
        reference_launch_sha=d18e63bb72a05901caf8634bba2373a1cbed281b603a969811ab7b36d66c1dfe
        reference_inputs_sha=21e449ab5fcde0527781f3878f83f8bb1aae4b0ac92e70411295ff2edc5934cc
        fixed_answers_sha=2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5
        receipt="spare-cold32-scoped-megamoe-${mode#cold32-}-sqlite.json"
        ;;
    primary-cold32-cross-cycle)
        profile=32768
        reference_receipt_sha=94a4d23f8264642f08c8dbe45a1d808a8497fa28cad5174a1f2ee3b5f7e4f2ce
        reference_launch_sha=27a1a3262e3738ce7805b4b56ef585dec503c1669756dcc2372a5f64e7e72379
        reference_inputs_sha=5c39b1ecd845887074651b9b096aa03aacf52cf30a67efc93683b86927dd2494
        fixed_answers_sha=2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5
        receipt=primary-cold32-cross-cycle-sqlite.json
        ;;
    *) exit 64 ;;
esac
[[ -z "$previous" || "$mode" == cold32-prefill24576 || "$mode" == primary-cold32-cross-cycle ]]
label="cold$((profile / 1024))"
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

printf 'checking-frozen-%s-reference\n' "$label" >queue.phase
if [[ "$mode" == primary-cold32-cross-cycle ]]; then
    previous=$(realpath -e -- "${previous:?Expected the xLLM repeat controller}")
    reference=$pair
    reference_receipt="$reference/independent-sqlite.R5CPCz/cold32-cold64.json"
    export_tool="$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py"
else
    [[ $(cat "$pair/pair.exit") == 0 ]]
    reference=$(realpath -e -- "$(cat "$pair/candidate.path")")
    [[ "$reference" == "$pair/"candidate.* ]]
    reference_receipt="$reference/independent-$label.json"
    export_tool="$pair/export_sglang_receipt.py"
fi
[[ $(cat "$reference/formal.exit") == 0 ]]
printf '%s\n' \
    "$reference_receipt_sha  $reference_receipt" \
    "$reference_launch_sha  $reference/launch.sh" \
    "$reference_inputs_sha  $reference/inputs.sha256" \
    "$fixed_answers_sha  $reference/fixed-answer-$profile.json" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $export_tool" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $payload" |
    tee frozen-reference.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
if [[ "$mode" != primary-cold32-cross-cycle ]]; then
    python3 -B "$pair/bind_target_verify_graph_pair.py" verify \
        "$(cat "$pair/control.path")" "$reference" "$pair/graph-overlay" >scoped-megamoe-verified.json
fi
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
tar --no-same-owner --touch -xzf "$payload" -C "$stage"
(cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$stage/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$stage/"
if [[ "$mode" == *cold32-cross-cycle ]]; then
    python3 -B "$job/prepare_refill_spare.py" "$reference/runtime/refill_route/balanced_refill.py" \
        "$stage/refill_cross_cycle.py"
fi
if [[ "$mode" == cold64-compact-grid ]]; then
    python3 -B "$job/prepare_compact_verify_grid.py" "$pair/graph-overlay/decode_cuda_graph_runner.py" \
        "$stage/compact_verify_grid.py"
    toolkit_image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
    window_file=/sgl-workspace/sglang/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py
    docker run --rm --runtime runc --network none --entrypoint cat "$toolkit_image" "$window_file" \
        >"$job/pinned_dspark_verify_window.py"
    python3 -B "$job/prepare_ragged_verify_window.py" "$job/pinned_dspark_verify_window.py" \
        "$stage/dspark_verify_window.py"
fi
if [[ "$mode" == cold32-prefill24576 ]]; then
    readiness="$stage/peer-support/recipe/check_ready.py"
    benchmark="$stage/runtime/run_benchmark.py"
    printf '%s\n' \
        "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70  $readiness" \
        "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933  $benchmark" |
        sha256sum --check --strict
    python3 -B - "$readiness" "$benchmark" <<'PY'
from pathlib import Path
import sys

for name, old in zip(sys.argv[1:], ('"chunked_prefill_size": 8192,', "cfg['chunked_prefill_size']==8192")):
    path = Path(name)
    source = path.read_text()
    assert source.count(old) == 1
    revised = source.replace(old, old.replace('8192', '6144'))
    compile(revised, str(path), 'exec')
    path.write_text(revised)
PY
fi
if [[ "$mode" == primary-cold32-cross-cycle ]]; then
    python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" >"$stage/relocation.json"
else
    python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" \
        --model-root "$model" --model-controls "$reference/peer-support/model-controls.sha256" >"$stage/relocation.json"
fi
printf '%s\n' "$model" >"$stage/model.path"
if [[ "$mode" == cold64-compact-grid ]]; then
    backend=runtime/compat/runtime/g31/native/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py
    python3 -B "$job/prepare_ragged_verify_metadata.py" "$stage/$backend"
fi
if [[ "$mode" == cold32-prefill24576 ]]; then
    python3 -B prepare_qli_40k.py "$stage/runtime" --rows 6144 >qli-6144-source-sha256.json
    mhc_model="$stage/runtime/continuation_G133_fixed_sampling_256K_20261116/candidate/deepseek_v4_mhc.py"
    printf '%s\n' "2b2aa72a62953d43c50bab00bfa7b46c96284411724023a474afa4589a2fa43b  $mhc_model" |
        sha256sum --check --strict
    python3 -B - "$mhc_model" "$stage/runtime/run_benchmark.py" <<'PY' >mhc-1536-source-sha256.json
from hashlib import sha256
import json
from pathlib import Path
import sys

model, benchmark = map(Path, sys.argv[1:])
model_code = model.read_text()
original = 'x.shape[0] >= 2048'
assert model_code.count(original) == 7
model_code = model_code.replace(original, '(x.shape[0] == 1536 or x.shape[0] >= 2048)')
benchmark_code = benchmark.read_text()
for old, new in (("h['rows']>=2048", "h['rows']==1536"), ("e['rows']>=2048", "e['rows']==1536")):
    assert benchmark_code.count(old) == 1
    benchmark_code = benchmark_code.replace(old, new)
outputs = {model: model_code, benchmark: benchmark_code}
for path, code in outputs.items():
    compile(code, str(path), 'exec')
    path.write_text(code)
print(json.dumps({path.name: sha256(code.encode()).hexdigest() for path, code in outputs.items()}, indent=2))
PY
fi

mhc=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
test ! -e "$reference/$mhc/lock"
mhc_manifest="$pair/mhc-host-seed.sha256"
if [[ "$mode" == primary-cold32-cross-cycle ]]; then
    mhc_manifest="$job/mhc-host-seed.sha256"
    (cd -- "$reference/$mhc" && sha256sum build.ninja mhc_post.o mhc_post.so .ninja_deps .ninja_log) \
        >"$mhc_manifest"
fi
(cd -- "$reference/$mhc" && sha256sum --check --strict --quiet "$mhc_manifest")
mkdir -p -- "$stage/$mhc"
while read -r _ file; do
    [[ "$file" =~ ^[.a-zA-Z0-9_]+$ && -f "$reference/$mhc/$file" && ! -L "$reference/$mhc/$file" ]]
    cp -p -- "$reference/$mhc/$file" "$stage/$mhc/$file"
done <"$mhc_manifest"
(cd -- "$stage/$mhc" && sha256sum --check --strict --quiet "$mhc_manifest")

python3 -B - "$reference" "$stage" "$mode" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, stage = map(Path, sys.argv[1:3])
mode = sys.argv[3]
reference_name = (reference / "name").read_text().strip()
stage_name = (stage / "name").read_text().strip()
previous = (reference / "launch.sh").read_bytes()
review_path = stage / "launch-review.json"
review = json.loads(review_path.read_bytes())
prior_review = json.loads((reference / "launch-review.json").read_bytes())
for key in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256"):
    if review[key] != prior_review[key]:
        raise ValueError(f"Frozen serving input differs: {key}")
argv = [arg.replace(str(reference), str(stage)).replace(reference_name, stage_name)
        for arg in shlex.split(previous.decode())]
if mode != "primary-cold32-cross-cycle":
    assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE=1") == 1
    assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1") == 1
assert not any(arg.startswith("SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE=") for arg in argv)
if mode == "cold64-megamoe15":
    flag, original, candidate = "target_verify_graph_max_common_dispatch_rows", 20, 15
    target = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
    suffix = f":{target}:ro"
    index, = (i for i, arg in enumerate(argv) if arg.endswith(suffix))
    source = Path(argv[index][:-len(suffix)])
    baseline = source.read_bytes()
    assert sha256(baseline).hexdigest() == "c9878561432789c6d0bfc5e21b8720a0a7c3d27715cfe5f1424d42ec5661951e"
    text = baseline.decode()
    scope = "_in_target_verify_graph = ContextVar(\"in_target_verify_graph\", default=False)\n"
    anchor = "            if dispatch_rows and (not graph_only or dispatch_rows <= 20):\n"
    assert text.count(scope) == text.count(anchor) == 1
    text = text.replace(scope, scope + "_logged_verify_dispatch_choices = set()\n")
    text = text.replace(anchor, '''            if graph_only and dispatch_rows and dispatch_rows not in _logged_verify_dispatch_choices:
                _logged_verify_dispatch_choices.add(dispatch_rows)
                print(f"TASK18_VERIFY_CAP15 rows={dispatch_rows} optimized={dispatch_rows <= 15}", flush=True)
            if dispatch_rows and (not graph_only or dispatch_rows <= 15):
''')
    provider = stage / "fuseep_verify_cap15.py"
    compile(text, str(provider), "exec")
    provider.write_text(text)
    argv[index] = f"{provider}{suffix}"
elif mode == "cold64-total-requests":
    flag, original, candidate = "--load-balance-method", "round_robin", "total_requests"
    target = "/sgl-workspace/sglang/python/sglang/srt/managers/data_parallel_controller.py"
    suffix = f":{target}:ro"
    controller, = (Path(arg[:-len(suffix)]) for arg in argv if arg.endswith(suffix))
    assert sha256(controller.read_bytes()).hexdigest() == "970301ab91dde4edcb2edc53abe568b66004896df9bca16102fab30900b51d66"
    assert flag not in shlex.split(argv[-1])
    argv[-1] += f" {flag} {candidate}"
elif mode == "cold64-compact-grid":
    flag, original, candidate = "dspark_target_verify_graph", "static_20", "compact_8_12_16_20"
    target = "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
    suffix = f":{target}:ro"
    mounts = [i for i, arg in enumerate(argv) if arg.endswith(suffix)]
    index, = mounts
    base = Path(argv[index][:-len(suffix)])
    assert sha256(base.read_bytes()).hexdigest() == "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"
    grid = stage / "compact_verify_grid.py"
    assert not any(arg.startswith("SGLANG_RAGGED_VERIFY_MODE=") for arg in argv)
    assert "--speculative-dspark-sps-table-path" not in shlex.split(argv[-1])
    argv[index] = f"{grid}{suffix}"
    pos = argv.index("--entrypoint")
    window = "/sgl-workspace/sglang/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py"
    assert not any(arg.endswith(f":{window}:ro") for arg in argv)
    argv[pos:pos] = [
        "-e", "SGLANG_RAGGED_VERIFY_MODE=compact",
        "-v", f"{stage}/dspark_verify_window.py:{window}:ro",
    ]
elif mode.endswith("cold32-cross-cycle"):
    flag, original, candidate = "balanced_refill_cross_cycle_spare", 0, 1
    assert argv.count("SGLANG_BALANCED_REFILL_ROUTE=1") == 1
    assert argv.count("SGLANG_BALANCED_REFILL_AUDIT=/task/refill_route_audit.jsonl") == 1
    assert sha256((stage / "refill_cross_cycle.py").read_bytes()).hexdigest() == "2cd91a692694647ed82bbdb92b32cdc30d8fe973a154f64dbd90c450cec38c4a"
    pos = argv.index("--entrypoint")
    argv[pos:pos] = ["-v", f"{stage}/refill_cross_cycle.py:/task/refill_route/balanced_refill.py:ro"]
else:
    flag, original, candidate = ("--prefill-decode-interval", 1, 3) if mode == "cold64-interval3" else (
        "--chunked-prefill-size", 32768, 24576)
    assert argv[-1].count(flag + " ") == 1
    server_args = shlex.split(argv[-1])
    assert server_args[server_args.index(flag) + 1] == str(original)
    argv[-1] = argv[-1].replace(f"{flag} {original}", f"{flag} {candidate}", 1)
if mode == "cold32-prefill24576":
    assert not any(arg.startswith("SGLANG_QLI_LOCAL_WARM_ROWS=") for arg in argv)
    pos = argv.index("--entrypoint")
    argv[pos:pos] = ["-e", "SGLANG_QLI_LOCAL_WARM_ROWS=6144"]
updated = (shlex.join(argv) + "\n").encode()
(stage / "launch.sh").write_bytes(updated)
review["formal_launch_sha256"] = sha256(updated).hexdigest()
review_path.write_text(json.dumps(review, indent=2) + "\n")
print(json.dumps({"baseline_sha256": sha256(previous).hexdigest(),
                  "candidate_sha256": review["formal_launch_sha256"],
                  "only_option": [flag, original, candidate]}, indent=2))
PY
(
    cd -- "$stage"
    {
        awk '{print $2}' "$reference/inputs.sha256"
        if [[ "$mode" == cold32-prefill24576 ]]; then
            printf '%s\n' peer-support/recipe/check_ready.py runtime/run_benchmark.py \
                runtime/combined_qli/qli_query_parallel.py runtime/combined_qli/qli_local_preparation.py \
                runtime/combined_qli/qli_warm_validation.py runtime/combined_qli/a3_source_components.py
            printf '%s\n' "${mhc_model#"$stage/"}"
        elif [[ "$mode" == cold64-megamoe15 ]]; then
            printf '%s\n' fuseep_verify_cap15.py
        elif [[ "$mode" == *cold32-cross-cycle ]]; then
            printf '%s\n' refill_cross_cycle.py
        elif [[ "$mode" == cold64-compact-grid ]]; then
            printf '%s\n' compact_verify_grid.py dspark_verify_window.py "$backend"
        fi
    } | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles "$profile" >"aisbench-$label-command-plan.json"
)

if [[ "$mode" == cold32-prefill24576 && -n "$previous" ]]; then
    previous=$(realpath -e -- "$previous")
    [[ $(cat "$previous/queue.exit") == 1 ]]
    old_stage=$(realpath -e -- "$(cat "$previous/candidate.path")")
    [[ "$old_stage" == "$previous/"candidate.* && $(cat "$old_stage/formal.exit") == 1 ]]
    grep -Fq 'vendor_hits/rank0.json' "$old_stage/aisbench.log"
    python3 -B - "$old_stage" "$stage" <<'PY' >retry-compile-seed.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import sys

old, new = map(Path, sys.argv[1:])
def launch(root):
    name = (root / 'name').read_text().strip()
    args = shlex.split((root / 'launch.sh').read_text())
    normalized = [arg.replace(str(root), '<stage>').replace(name, '<container>') for arg in args]
    location, = (arg.split('=', 1)[1] for arg in args if arg.startswith('TRITON_CACHE_DIR='))
    return normalized, Path(location).relative_to('/task')

arguments, relative = launch(old)
assert (arguments, relative) == launch(new)
source = (old / 'runtime' / relative).resolve(strict=True)
target = (new / 'runtime' / relative).resolve(strict=True)
source.relative_to(old / 'runtime')
target.relative_to(new / 'runtime')
selected = {}
for item in sorted(source.rglob('*')):
    assert not item.is_symlink()
    if not item.is_file() or item.suffix in {'.lock', '.tmp'}:
        continue
    key = item.relative_to(source)
    dest = target / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = item.read_bytes()
    if dest.exists():
        assert dest.read_bytes() == content, key
    else:
        shutil.copy2(item, dest)
    selected[str(key)] = sha256(content).hexdigest()
assert any(key.endswith('.npubin') for key in selected)
print(json.dumps({'files_sha256': selected, 'device_binaries': sum(p.endswith('.npubin') for p in selected)}, indent=2))
PY
fi

if [[ "$mode" == primary-cold32-cross-cycle ]]; then
    printf 'waiting-for-primary-xllm-qualified-engine-repeat\n' >queue.phase
    pid=$(cat "$previous/repeat.pid")
    deadline=$((SECONDS + 21600))
    until [[ -s "$previous/repeat.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$previous/repeat.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
    [[ $(cat "$previous/repeat.exit") == 0 ]] || exit 77
    printf 'running-primary-cold32-cross-cycle\n' >queue.phase
else
    printf 'running-spare-%s-scoped-megamoe-%s\n' "$label" "${mode#*-}" >queue.phase
fi
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" "$profile" >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
if [[ "$mode" == cold64-megamoe15 ]]; then
    grep -Eq 'TASK18_VERIFY_CAP15 rows=(5|10|15) optimized=True' "$stage/docker.log"
    grep -qF 'TASK18_VERIFY_CAP15 rows=20 optimized=False' "$stage/docker.log"
elif [[ "$mode" == cold64-total-requests ]]; then
    grep -qF "load_balance_method': 'total_requests'" "$stage/docker.log"
elif [[ "$mode" == cold64-compact-grid ]]; then
    grep -qF 'DSpark aligned compact target verify graph token tiers: [8, 12, 16, 20]' "$stage/docker.log"
fi
report=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
test -n "$report"
if [[ "$mode" == *cold32-cross-cycle ]]; then
    python3 -B - "$report/accepted_phases.json" "$stage/runtime/refill_route_audit.jsonl" \
        <<'PY' >cross-cycle-formal-dispatch.json
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

report_raw, route_raw = (Path(arg).read_bytes() for arg in sys.argv[1:])
formal, = (phase for phase in json.loads(report_raw)["phase_checks"]
           if phase["phase"] == "formal" and phase["input_tokens"] == 32768)
times = formal["SQLite_timestamp_contract"]
events = [json.loads(line) for line in route_raw.splitlines()]
rows = [row for row in events
        if times["SQLite_first_request_wall"] <= row["wall"] <= times["SQLite_last_request_wall"]]
assert len(rows) == formal["successful"] == 32
reasons = Counter(row["reason"] for row in rows)
print(json.dumps({"accepted_report_sha256": sha256(report_raw).hexdigest(),
                  "route_log_sha256": sha256(route_raw).hexdigest(),
                  "formal_events": len(rows),
                  "formal_dispatches_by_dp": dict(sorted(Counter(row["selected"] for row in rows).items())),
                  "reason": dict(reasons),
                  "cross_cycle_triggered": reasons["fresh_spare_across_cycle"] > 0}, indent=2))
PY
fi
python3 -B "$export_tool" "$report" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt.next"
mv -- "$receipt.next" "$receipt"
if [[ "$mode" == primary-cold32-cross-cycle ]]; then
    printf '%s-formal-and-quality-verified\n' "$mode" >queue.phase
else
    printf 'spare-%s-formal-and-quality-verified\n' "$mode" >queue.phase
fi
