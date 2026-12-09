"""Prepare the four-slice adapter in a fresh copy of the two-slice experiment."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

MODEL_MODULE = "packed-source/deepinfer/ascend_910c/ops/moe_native_w8_prefill.py"
ADAPTER_SHA = "6c45e76fae94079f5968236170116ce1da6afaeaf8db7c2c9c220d02c3338d29"
BASE_ADAPTER_SHA = "dbb8e689baff8e8f4a7ec76d2bb7d0e218ff9da94d84e6bddc9c89362c97232e"
BASE_LAUNCHER_SHA = "0704b33d64530ebbe3ff0ca448520640caabe23a3212e32ee75f03f3e584a875"
FIXTURE_FILES = (
    "attention_backend.py", "attention_prefill_packed.py", "model-overlay.json",
    "moe_candidate.py", "packed-overlay.sha256", "packed-source",
    "probe_deepinfer_head32_quality.py", "run_xllm_aisbench.py", "seed_physical_ca.py",
)

BOOT_GUARD = """  if awk '/# GPU blocks:/ && $NF ~ /^[0-9]+$/ { ++seen; if (int($NF * 128 * 0.8) < 270336) ++short }
          END { exit !(seen >= 4 && short > 0) }' "$out/engine.log"; then
    echo "Measured DeepInfer KV blocks cannot satisfy the original 270336-token model limit"
    grep '# GPU blocks:' "$out/engine.log" >"$out/cache-capacity-rejected.txt"
    exit 79
  fi
"""


def replace_one(text, old, replacement):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected two-slice source at {old[:80]}")
    return text.replace(old, replacement, 1)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ("earlier", "probe", "destination"):
        cli.add_argument(label, type=Path)
    opts = cli.parse_args()
    src = opts.earlier / "candidate"
    dst = opts.destination / "candidate"
    module = opts.probe / "moe_native_w8_prefill.py"
    if (digest(src / MODEL_MODULE), digest(src / "launch.sh"), digest(module)) != (
        BASE_ADAPTER_SHA, BASE_LAUNCHER_SHA, ADAPTER_SHA
    ):
        raise ValueError("Adapter or launcher preimage differs")
    dst.mkdir()
    for name in FIXTURE_FILES:
        if (src / name).is_dir():
            shutil.copytree(src / name, dst / name)
        else:
            shutil.copy2(src / name, dst / name)
    shutil.copy2(module, dst / MODEL_MODULE)
    launcher = (src / "launch.sh").read_text()
    ready = '  sleep 15\ndone\nmv -- "$out/models.json.next"'
    (dst / "launch.sh").write_text(replace_one(launcher, ready, BOOT_GUARD + ready))
    probes = (str(p) for p in ("launch.sh", "moe_candidate.py",
        "packed-source/deepinfer/model_executor/parallel_utils/userbuffer.py",
        MODEL_MODULE, "model-overlay.json"))
    (dst / "native-w8-prefill.sha256").write_text(
        "".join(f"{digest(dst / p)}  {p}\n" for p in probes)
    )
    driver = (opts.earlier / "run-formal-ccl112-verified.sh").read_text()
    driver = replace_one(driver, '[[ "$probe_status" == 0 || "$probe_status" == 124 ]] || exit 77',
                         '[[ "$probe_status" == 0 || "$probe_status" == 124 || "$probe_status" == 137 ]] || exit 77')
    driver = replace_one(driver, 'if [[ "$probe_status" == 124 ]]; then', 'if [[ "$probe_status" != 0 ]]; then')
    driver = replace_one(driver, 'stage/"drained-ccl112-proof.json"', 'stage/"drained-four-slice-proof.json"')
    driver = replace_one(driver, '(?:rank|close_marker)', '(?:rank|diagnostic|close_marker)')
    driver = replace_one(driver,
        'ranks = list(range(16))\nfor width', 'ranks = list(range(16))\n'
        'contexts = [r for r in rows if r.get("diagnostic") == "resident-context"]\n'
        'if sorted(r["rank"] for r in contexts) != ranks or any(\n'
        '    (r["physical_dispatch_rows"], r["hccl_buffer_mib"], r["native_fragments"]) != (544, 72, 4)\n'
        '    for r in contexts\n'
        '):\n    raise ValueError("Expected four-slice adapter context on each rank")\nfor width')
    driver = replace_one(driver, 'and r["physical_dispatch_rows"] == 1056 and r["hccl_buffer_mib"] == 112',
                         'and r["physical_dispatch_rows"] == 544')
    driver = replace_one(driver, 'or dispatch_rows != 1056:', 'or dispatch_rows != 544:')
    driver = replace_one(driver, "running-native-adapter-memory-bounded-cold256",
                         "running-four-slice-adapter-cold256")
    (opts.destination / "run-formal-four-slice-verified.sh").write_text(driver)


if __name__ == "__main__":
    main()
