"""Bind the verified dynamic SWA kernels and seed the unchanged Engram hash group."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

from prepare_pr3011_hc_post_reuse import replace_once


PIN = {"runner": "7b039ed230ad20e1e2afaa5052b7e50535697fceeb085fa0a1cea8fff8d62868",
       "trial": "710fca0700bb2715f34c2aa728a0e9dd58b4d0f520e070623f8a7832fefabdc7"}
RECEIPT = "b888e7a22e10789240c4d43de713207b5023d1f2cc8b6da7e9e483da6979cfe1"
ENGRAM = "451525b09aa3f6b2b9ed922d1b4c221875ba870ce97601018e94d976f9f6bdb8"
HASH_MEMBERS = {f"_hash_kernel.{suffix}" for suffix in ("json", "npubin", "ttadapter", "ttir")}


def digest(source):
    return sha256(source.read_bytes()).hexdigest()


def prepare_runner(text):
    marker = "python_overlays=()\n"
    return replace_once(text, marker, marker + '''swa_path=$(realpath -e "${TASK18_XLLM_DYNAMIC_SWA_DIR:?}")
[[ "$runtime_profile" == pr3011 && "$swa_path" == "$root/pr3011-cold-tier."*/dynamic-swa ]]
(cd "$swa_path" && sha256sum --check --strict --quiet SHA256SUMS)
for name in prefill_swa private_swa; do
  python_overlays+=(-v "$swa_path/$name.py:$package/xllm_kernel/ops/attention/dsv41/_triton/$name.py:ro")
done
''')


def prepare_trial(text):
    setting = 'unset TASK18_XLLM_PR3011_TRITON_SEED TASK18_XLLM_PR3011_KV_HEADROOM\n'
    text = replace_once(text, setting, '''export TASK18_XLLM_DYNAMIC_SWA_DIR="$stage/dynamic-swa"
(cd "$TASK18_XLLM_DYNAMIC_SWA_DIR" && sha256sum --check --strict --quiet SHA256SUMS)
''' + setting)
    end = '"$root/launch_xllm_pr2844_ranks.sh" deepseek_v41.py\n'
    text = replace_once(text, end, '''"$root/launch_xllm_pr2844_ranks.sh" deepseek_v41.py dynamic-swa/prefill_swa.py dynamic-swa/private_swa.py
''')
    seed = '    mv -- seed-receipt.json.next seed-receipt.json\n'
    return replace_once(text, seed, seed + '''    python3 -B prepare_xllm_cold64_dynamic_swa_integration.py seed triton-seed \\
        "${TASK18_XLLM_LATE_HASH_SOURCE:?}" \\
        "$package/xllm_kernel/ops/engram/_triton/deepseek_v41_engram.py" >engram-hash-seed.json
''')


def seed_hash(seed, run, source):
    assert digest(source) == ENGRAM
    receipt = run / "aisbench/formal_65536_validated.json"
    assert digest(receipt) == RECEIPT
    report = json.loads(receipt.read_bytes())
    q = report["request"]
    assert (q["phase"], q["successful"], q["input_tokens"], q["output_tokens"]) == ("formal", 32, 65536, 1024)
    assert q["exact_actual_inputs_match_shared_dataset"] and not report["steady_activity_passed"]
    manifest = seed / "seed-manifest.json"
    data = json.loads(manifest.read_bytes())
    assert (run / "build.sha256").read_text().split()[0] == data["identity"]["engine_sha256"]
    group, = (PurePosixPath(name) for name in report["changed_compile_artifacts"]
              if PurePosixPath(name).name == "__grp___hash_kernel.json")
    assert len(group.parts) == 4 and group.parts[:2] == ("cache", "triton") and ".." not in group.parts
    parent = (run / group.parent).resolve(strict=True)
    parent.relative_to(run)
    source_files = {name: parent / name for name in HASH_MEMBERS | {group.name}}
    assert all(path.is_file() and not path.is_symlink() for path in source_files.values())
    children = json.loads(source_files[group.name].read_bytes())["child_paths"]
    assert set(children) == HASH_MEMBERS
    for name, reference in children.items():
        assert Path(reference).resolve(strict=True) == source_files[name]
    target = seed / group.parent
    target.mkdir()
    new_hashes = {}
    for name, source_file in sorted(source_files.items()):
        relative = str(group.parent / name)
        assert relative not in data["files"]
        payload = source_file.read_bytes()
        (target / name).write_bytes(payload)
        new_hashes[relative] = sha256(payload).hexdigest()
    data["files"].update(new_hashes)
    data["group_member_paths"][str(group)] = {name: str(group.parent / name) for name in children}
    temporary = manifest.with_suffix(".next")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(manifest)
    return {"source_receipt_sha256": RECEIPT, "consumer_source_sha256": ENGRAM, "added_artifacts": new_hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for mode in PIN:
        child = commands.add_parser(mode)
        child.add_argument("source", type=Path)
        child.add_argument("destination", type=Path)
    seeder = commands.add_parser("seed")
    for name in ("cache", "run", "engram_source"):
        seeder.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "seed":
        result = seed_hash(args.cache.resolve(), args.run.resolve(), args.engram_source)
    else:
        assert digest(args.source) == PIN[args.action]
        renderer = {"runner": prepare_runner, "trial": prepare_trial}[args.action]
        with args.destination.open("x") as output:
            output.write(renderer(args.source.read_text()))
        result = {"source_sha256": PIN[args.action], "candidate_sha256": digest(args.destination)}
    print(json.dumps(result, indent=2, allow_nan=False))
