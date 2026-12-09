"""Prepare a guarded four-slice capped candidate with the measured cold-256K launch."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

MODULE = "packed-source/deepinfer/ascend_910c/ops/moe_native_w8_prefill.py"
ADAPTER = "0f1e224fb4b6baf6ed2c5df9a2985bd5a2357f7e81d09a85a70476bbb9d73167"
SOURCE_PINS = {
    "moe_candidate.py":"be350f6aa0e4b6d4aba5fda7ebc5e23afb4af4a45d340f8783c757d618e5c478",
    "launch.sh":"1d7752fcb523d07db6170e082cf24b187baa25c24894ce56dddf460ba282665d",
    MODULE:"6c45e76fae94079f5968236170116ce1da6afaeaf8db7c2c9c220d02c3338d29",
}
DRIVER_SHA = "b91f29f9107acc2d8ac3f41fa49abdd0fd2b6add66bcd4dc321680eec3835416"
FILES = (
    "attention_backend.py", "attention_prefill_packed.py", "model-overlay.json",
    "moe_candidate.py", "packed-overlay.sha256", "packed-source", "launch.sh",
    "probe_deepinfer_head32_quality.py", "run_xllm_aisbench.py", "seed_physical_ca.py",
)
START = "            if do_cpu_sync and self.native_w8_prefill is not None:\n"
BOUND = '''            use_native = do_cpu_sync and self.native_w8_prefill is not None
            if use_native:
                use_native = self.native_w8_prefill.can_dispatch(
                    topk_idx, input_metadata.valid_token_mask,
                )
                if not use_native and not getattr(self.native_w8_prefill.owner, "_guarded_receive_fallback_logged", False):
                    logger.info("Capped W8A8 Prefill fell back rank=%s layer=%s", PG.get_rank(), self.layer_idx)
                    self.native_w8_prefill.owner._guarded_receive_fallback_logged = True
            if use_native:
'''


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"The verified reference has changed at {old[:80]}")
    return text.replace(old, new, 1)


def driver_for_guard(driver):
    s=replace(driver,'pid=$(cat "$adapter/probe.pid")','pid=$(cat "$adapter/queue.pid")')
    s=replace(s,'until [[ -s "$adapter/probe.exit" ]]; do','until [[ -s "$adapter/queue.exit" ]]; do')
    s=replace(s,'kill -0 "$pid" 2>/dev/null || [[ -s "$adapter/probe.exit" ]] || exit 76',
              'kill -0 "$pid" 2>/dev/null || [[ -s "$adapter/queue.exit" ]] || exit 76')
    i=s.index('probe_status=$(cat "$adapter/probe.exit")\n')
    j=s.index('python3 -B - "$adapter/probe.jsonl"',i)
    s=s[:i]+'''probe_status=$(cat "$adapter/probe.exit")
[[ $(cat "$adapter/queue.exit") == "$probe_status" ]]
[[ "$probe_status" == 0 || "$probe_status" == 124 ]]
probe_name="task18-deepinfer-w8-guarded-${adapter##*.}"
[[ -z $(docker ps --filter "label=task18.run=$probe_name" --format '{{.Names}}') ]]
''' +s[j:]
    s=replace(s,'(544, 72, 4)','(544, 72, 4)')
    s=replace(s,'and r["physical_dispatch_rows"] == 544','and r["physical_dispatch_rows"] == 544 and r["max_receive"] == 8192')
    s=replace(s,'closed = sorted(r["rank"] for r in rows if r.get("close_marker") == "native-context-released")',
'''boundaries = [r for r in rows if r.get("diagnostic") == "guard-boundary"]
if sorted(r["rank"] for r in boundaries) != ranks or not all(
    r["at_cap_allowed"] and r["over_cap_fallback"] and r["invalid_seen"] for r in boundaries
):
    raise ValueError("The per-rank receive-limit and fallback tests did not close")
closed = sorted(r["rank"] for r in rows if r.get("close_marker") == "native-context-released")''')
    return replace(s,"running-four-slice-adapter-cold256","running-guarded-cap-adapter-cold256")


def stage(base, probe, output):
    old=base/"candidate"
    source_driver=base/"run-formal-four-slice-verified.sh"
    adapter=probe/"moe_native_w8_prefill.py"
    if (old/"trial.exit").read_text().strip()!="0":
        raise ValueError("The four-slice run must have passed its own verifier")
    for name,expected in SOURCE_PINS.items():
        if digest(old/name)!=expected:
            raise ValueError(f"Unexpected original runtime source: {name}")
    if digest(adapter)!=ADAPTER or digest(source_driver)!=DRIVER_SHA:
        raise ValueError("Adapter or controller differs from the reviewed recipe")
    new=output/"candidate"
    new.mkdir()
    for name in FILES:
        origin=old/name
        if origin.is_dir():
            shutil.copytree(origin,new/name)
        else:
            shutil.copy2(origin,new/name)
    shutil.copy2(adapter,new/MODULE)
    mlp=new/"moe_candidate.py"
    candidate=replace(mlp.read_text(),START,BOUND)
    compile(candidate,str(mlp),"exec")
    mlp.write_text(candidate)
    manifest=[]
    for line in (old/"native-w8-prefill.sha256").read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        if digest(old/name)!=expected:
            raise ValueError(f"Original adapter manifest mismatch: {name}")
        manifest.append(f"{digest(new/name)}  {name}\n")
    (new/"native-w8-prefill.sha256").write_text("".join(manifest))
    (output/"run-formal-guarded-cap-verified.sh").write_text(driver_for_guard(source_driver.read_text()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","probe","output"):
        parser.add_argument(name,type=Path)
    stage(**vars(parser.parse_args()))
