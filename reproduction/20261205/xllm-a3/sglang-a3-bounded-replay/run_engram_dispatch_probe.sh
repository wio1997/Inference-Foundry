#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
paired=$(realpath -- "$2")
source_assets=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
cd -- "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() { local rc=$?; printf '%s\n' "$rc" >probe.exit.next; mv -f -- probe.exit.next probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat "$paired/pair.exit") == 0 && $(cat "$source_assets/pair.exit") == 0 ]]
previous=$(realpath -- "$(cat "$paired/candidate.path")")
model=$(realpath -- "$(cat "$previous/model.path")")
relocator="$(cat "$source_assets/control.path")/relocate_sglang_bounded_replay.py"
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $source_assets/payload.tar.gz" \
    "65ec0e5faf83ed6b67393b77342be204dd472a15371885b5a89e8d1e0d7f2d28  $source_assets/support.tar.gz" \
    "70edab4268aa829e8580afc27b513bbd173c32ed165394f069a91639d6fa4b38  $relocator" |
    sha256sum --strict --check

stage=$(mktemp -d "$job/probe.XXXXXX")
mkdir support
tar --no-same-owner --touch -xzf "$source_assets/support.tar.gz" -C support
tar --no-same-owner --touch -xzf "$source_assets/payload.tar.gz" -C "$stage"
(cd -- "$stage" && sha256sum --strict --check --quiet transfer-files.sha256)
cp -- "$relocator" "$stage/relocate_sglang_bounded_replay.py"
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" --model-root "$model" \
    --model-controls "$job/support/peer-support/model-controls.sha256" >"$stage/relocation.json"
cp -a support/peer-support support/smoke-reference support/run_sglang_a3_tail_formal.sh "$stage/"
python3 -B prepare_sglang_engram_dispatch_trace.py \
    "$stage/runtime/compat/runtime/g31/engram.py" "$stage/engram-dispatch-probe.py" >probe-source.sha256

python3 -B - "$stage" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

stage = Path(sys.argv[1])
launcher = stage / "launch.sh"
args = shlex.split(launcher.read_text())
flag = "SGLANG_NPU_FUSED_ENGRAM_GATE=0"
assert args.count(flag) == 1
args[args.index(flag)] = flag[:-1] + "1"
dest = "/sgl-workspace/sglang/python/sglang/srt/layers/engram.py:ro"
old, = [i for i, a in enumerate(args) if i and args[i-1] == "-v" and a.endswith(":" + dest)]
args[old] = f"{stage / 'engram-dispatch-probe.py'}:{dest}"
entry = args.index("--entrypoint")
args[entry:entry] = ["-e", "SGLANG_ENGRAM_DISPATCH_TRACE=1"]
launcher.write_text(shlex.join(args) + "\n")
review = stage / "launch-review.json"
record = json.loads(review.read_text())
record["formal_launch_sha256"] = sha256(launcher.read_bytes()).hexdigest()
review.write_text(json.dumps(record, indent=2) + "\n")
base = (stage / "run_sglang_a3_tail_formal.sh").read_bytes()
assert sha256(base).hexdigest() == "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92"
boundary = b"printf 'cold-%s-aisbench"
assert base.count(boundary) == 1
(stage / "run_dispatch_probe.sh").write_bytes(base.split(boundary)[0])
PY
cat >>"$stage/run_dispatch_probe.sh" <<'SH'
printf 'running-one-cold256-dispatch-request\n' >formal.phase
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$name" |
    awk '/^SGLANG_(NPU_FUSED_ENGRAM_GATE|ENGRAM_DISPATCH_TRACE)=/{print}' >dispatch-runtime-env.txt
grep -Fxq 'SGLANG_NPU_FUSED_ENGRAM_GATE=1' dispatch-runtime-env.txt
grep -Fxq 'SGLANG_ENGRAM_DISPATCH_TRACE=1' dispatch-runtime-env.txt
python3 -B - "$runtime/datasets/warmup_input_262144.jsonl" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import Request, ProxyHandler, build_opener

data = Path(sys.argv[1]).read_bytes()
assert sha256(data).hexdigest() == "e622a2f61b9d797eb8149c010c4201b9a28d717a62c1f03e360602ec4f1fc6d0"
item = json.loads(data.splitlines()[0])
assert item["input_tokens"] == 262144
client = build_opener(ProxyHandler({}))
url = "http://127.0.0.1:18167"
with client.open(url + "/v1/models", timeout=30) as response:
    model = json.load(response)["data"][0]["id"]
payload = json.dumps({"model":model, "prompt":item["question"], "max_tokens":16,
                      "temperature":0, "ignore_eos":True}).encode()
req = Request(url + "/v1/completions", data=payload, headers={"Content-Type":"application/json"})
with client.open(req, timeout=960) as response:
    usage = json.load(response)["usage"]
assert (usage["prompt_tokens"],usage["completion_tokens"]) == (262144,16)
Path("dispatch-request-usage.json").write_text(json.dumps(usage, indent=2)+"\n")
PY
grep -F '[engram_gate_dispatch_probe_loaded]' "$log" >dispatch-loaded.log
grep -F '[engram_gate_dispatch]' "$log" >dispatch-decisions.log || test "$?" -eq 1
printf 'engram-dispatch-probe-complete\n' >formal.phase
SH
(
    cd -- "$stage"
    { awk '{print $2}' ../support/inputs.sha256
      printf '%s\n' runtime/assets-state.json launch.sh launch-review.json engram-dispatch-probe.py run_dispatch_probe.sh; } |
        sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    bash -n run_dispatch_probe.sh
)
printf '%s\n' "$stage" >probe-stage.path
printf 'running-independent-dispatch-probe\n' >probe.phase
bash "$stage/run_dispatch_probe.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" '' 262144 >probe-controller.log 2>&1
printf 'engram-dispatch-probe-complete\n' >probe.phase
