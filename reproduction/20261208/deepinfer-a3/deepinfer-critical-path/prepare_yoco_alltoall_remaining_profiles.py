"""Retain the measured AllToAll runtime and extend quality checks to each tier."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys


CONTROL_LAUNCH = "5273fc899e80669f31d411ed8402fdd0528dc50d6b09ea97f671c89ba343f606"
MODEL_OVERLAY = "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb"


def prepare(original, target):
    run = original / "run_yoco140_alltoall_formal.sh"
    raw = run.read_bytes()
    if sha256(raw).hexdigest() != CONTROL_LAUNCH:
        raise ValueError("The retained 128K launcher changed")
    if sha256((original / "moe_candidate.py").read_bytes()).hexdigest() != MODEL_OVERLAY:
        raise ValueError("The candidate MoE source changed")
    code = raw.decode()
    first, mark, tail = code.rpartition("benchmark_exit=0\n")
    if not mark or not tail.endswith('exit "$benchmark_exit"\n'):
        raise ValueError("Unexpected scoring and quality section")
    measure, found, _ = tail.partition("docker exec -i -e no_proxy=127.0.0.1,localhost")
    if not found or '--phase-seconds "$phase_seconds" "${profile_args[@]}"' not in measure:
        raise ValueError("The scoring command changed")
    validate = """for profile in "${lengths[@]}"; do
  [[ -s "$out/aisbench/formal_${profile}_validated.json" ]] || continue
  receipt="$out/fixed-answer-$profile.json"
  docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - packed-yoco140-alltoall --input-tokens "$profile" \\
    --url http://127.0.0.1:18538/v1/completions <"$launcher_dir/probe_deepinfer_head32_quality.py" >"$receipt.next"
  mv -- "$receipt.next" "$receipt"
  python3 -B - "$receipt" "$profile" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_bytes())
assert (len(report["cases"]), len(report["short_controls"]), report["input_tokens"]) == (16, 2, int(sys.argv[2]))
assert all(row["exact_rendered_answer"] for key in ("cases", "short_controls") for row in report[key])
PY
done
exit "$benchmark_exit"
"""
    output = first + mark + measure + validate
    shutil.copytree(original, target, symlinks=True, ignore=shutil.ignore_patterns("active-run.path"))
    (target / "run_yoco140_alltoall_remaining.sh").write_text(output)
    metadata = target / "model-overlay.json"
    evidence = json.loads(metadata.read_bytes())
    evidence["candidate_launcher_sha256"] = sha256(output.encode()).hexdigest()
    evidence["fixed_answer_profiles"] = [32768, 65536, 262144]
    metadata.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    prepare(*(Path(path).resolve() for path in sys.argv[1:]))
