"""Build fresh matched 256K arms from the scored pair and the aligned EP16 proof."""

import argparse
import json
from pathlib import Path
import shlex
import shutil

from prepare_sglang_mega_moe_overlay import OPTION, prepare, replace_anchor
from relocate_sglang_mega_moe_pair import checksum, copy_pair_runtime, relocate


ARMS = ("original", "mega-moe")
QUALITY_SHA256 = "e3d3b6757ecc179d66ccba33e25b97d38262fb0c13d7d52c5f83a0257ec3303a"


def validate_device(proof, helper):
    if (proof / "probe.exit").read_text().strip() != "0":
        raise ValueError("Expected a successful EP16 empty-sender device probe")
    signed = dict((name, digest) for digest, name in (line.split(maxsplit=1)
                  for line in (proof / "inputs.sha256").read_text().splitlines()))
    if checksum(helper) != signed[helper.name] or checksum(proof / helper.name) != signed[helper.name]:
        raise ValueError("Device proof used a different routed adapter")
    rows = []
    decoder = json.JSONDecoder()
    for line in (proof / "probe.jsonl").read_text().splitlines():
        remaining = line.strip()
        while remaining.startswith("{"):
            record, end = decoder.raw_decode(remaining)
            remaining = remaining[end:].lstrip()
            if record.get("zero_senders"):
                rows.append(record)
    if len(rows) != 32 or {(r["rank"], r["rows"]) for r in rows} != {
        (rank, length) for rank in range(16) for length in (5, 20)
    }:
        raise ValueError("Device proof does not cover both shapes on each of the 16 ranks")
    for row in rows:
        rank, length = row["rank"], row["rows"]
        if (row["world"] != 16 or row["local_experts"] != 25 or not row["expert_counts_match"]
                or row["physical_dispatch_rows"] != length or len(row["replay_max_abs"]) != 4
                or row["local_input_rows"] != (length if rank % 4 else 0)
                or (rank % 4 == 0 and row["received_routes"] <= 0)):
            raise ValueError(f"Invalid device proof for rank {rank} and {length} rows")


def stage_pair(previous, output, proof, quality, base_port):
    if ((previous / "pair.exit").read_text().strip() != "76"
            or (previous / "active-arm").read_text().strip() != "mega-moe"
            or (previous / "original/benchmark.exit").read_text().strip() != "0"):
        raise ValueError("Expected the previous pair that scored the original and stopped during candidate startup")
    validate_device(proof, Path(__file__).with_name("sglang_mega_moe_routed.py"))
    if checksum(quality) != QUALITY_SHA256:
        raise ValueError("Expected the shared frozen fixed-answer generator")
    if not 1 <= base_port <= 65503:
        raise ValueError("Invalid HCCL port range base")

    output.mkdir()
    manifest = previous / "preparation.sha256"
    members = [line.split("  ", maxsplit=1)[1] for line in manifest.read_text().splitlines()]
    for name in members + ["preparation.sha256", "ep16-probe.jsonl", "ep16-probe.sha256"]:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / name, destination)
    for variant in ARMS:
        copy_pair_runtime(previous / variant / "runtime", output / variant / "runtime")
    model = Path((previous / "model.path").read_text().strip()).resolve(strict=True)
    relocation = relocate(output, model)

    overlay = prepare(output / "original/runtime", output / "aligned-provider")
    for file in (*overlay["overlays"], "overlay.json"):
        shutil.copyfile(output / "aligned-provider" / file, output / "overlay" / file)
    shutil.copyfile(proof / "probe.jsonl", output / "aligned-ep16-proof.jsonl")
    shutil.copyfile(quality, output / "probe_fixed_answer.py")
    members.extend(("aligned-ep16-proof.jsonl", "probe_fixed_answer.py"))

    normalized = []
    launches = {}
    for variant in ARMS:
        arm = output / variant
        launch = arm / "launch.sh"
        argv = shlex.split(launch.read_text())
        if any(token.startswith("HCCL_IF_BASE_PORT=") for token in argv):
            raise ValueError("The original launch already has an HCCL port override")
        at = argv.index("--entrypoint")
        argv[at:at] = ["-e", f"HCCL_IF_BASE_PORT={base_port}"]
        launch.write_text(shlex.join(argv) + "\n")
        launches[variant] = checksum(launch)
        name = (arm / "name").read_text().strip()
        normalized.append([part.replace(str(arm / "runtime"), "<RUNTIME>").replace(name, "<CONTAINER>")
                           for part in argv])
    left, right = normalized
    difference = [(a, b) for a, b in zip(left, right) if a != b]
    if len(left) != len(right) or difference != [(OPTION.removesuffix("1") + "0", OPTION)]:
        raise ValueError("The arms no longer differ by just the provider switch")

    runner = output / "run_pair.sh"
    code = runner.read_text()
    port_marker = "    [[ -z $(ss -Hl 'sport = :18167') ]]\n"
    code = replace_anchor(code, port_marker, port_marker +
                          f"    [[ -z $(ss -Hltn 'sport >= :{base_port} and sport <= :{base_port + 31}') ]]\n")
    done = '    printf \'%s\\n\' "$status" >"$arm/benchmark.exit"\n'
    quality_code = '''    if [[ "$status" == 0 ]]; then
        quality_status=0
        timeout --kill-after=20 1200 docker exec -i -e no_proxy=127.0.0.1,localhost "$name" \\
            python3 -B - "$variant" --input-tokens 262144 --url http://127.0.0.1:18167/v1/completions \\
            <"$stage/probe_fixed_answer.py" >"$arm/fixed-answer.json.next" 2>"$arm/fixed-answer.log" || quality_status=$?
        printf '%s\\n' "$quality_status" >"$arm/fixed-answer.exit"
        if [[ "$quality_status" == 0 ]]; then
            mv -- "$arm/fixed-answer.json.next" "$arm/fixed-answer.json"
        fi
    fi
'''
    runner.write_text(replace_anchor(code, done, done + quality_code))
    receipt = {"launch_sha256": launches, "only_launch_difference": difference[0],
               "overlay": overlay, "hccl_if_base_port": base_port,
               "dataset_sha256": relocation["dataset_sha256"],
               "aligned_ep16_proof_sha256": checksum(output / "aligned-ep16-proof.jsonl"),
               "quality_after_each_measured_arm": True}
    (output / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "preparation.sha256").write_text(
        "".join(f"{checksum(output / member)}  {member}\n" for member in members),
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ep16_proof", type=Path)
    parser.add_argument("quality_script", type=Path)
    parser.add_argument("--base-port", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(stage_pair(args.previous.resolve(strict=True), args.output.resolve(),
                                args.ep16_proof.resolve(strict=True), args.quality_script.resolve(strict=True),
                                args.base_port), indent=2))
