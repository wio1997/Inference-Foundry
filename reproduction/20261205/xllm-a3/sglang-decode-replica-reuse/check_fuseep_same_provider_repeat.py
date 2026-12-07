"""Compare 32K streamed outputs from two cold runs using the same FuseEP provider."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from audit_sglang_fuseep_model_pair import inspect_phase, output_digests, read


PROVIDER_FIELDS = ("provider_library_sha256", "provider_package_sha256", "provider_device_objects")


def arm(stage, split, load_times):
    if (stage / "pair.exit").read_text().strip() != "0":
        raise ValueError("The compared run must have finished successfully")
    launch = read(stage / "launch-preflight.json")
    root = stage / f"split-{split}"
    plan = launch["variants"][str(split)]
    mapped = read(root / "provider-mapped.json")
    if (mapped["mapped_processes"] != 16 or mapped["provider_sha256"] != plan["provider_library_sha256"]
            or mapped["device_objects"] != plan["provider_device_objects"]):
        raise ValueError("A run did not map the planned provider")
    runtime = Path((root / "runtime.path").read_text().strip()).resolve(strict=True)
    receipt, = (runtime / "results/sglang").glob("*/accepted_phases.json")
    original = read(receipt)
    phases = [phase for phase in original["phase_checks"] if phase["input_tokens"] == 32768]
    if len(phases) != 2 or {phase["phase"] for phase in phases} != {"warmup", "formal"}:
        raise ValueError("Both 32K phases are required")
    audited = {phase["phase"]: inspect_phase(receipt.parent, phase, load_times) for phase in phases}
    formal, = (phase for phase in phases if phase["phase"] == "formal")
    config = runtime / "configs/aisbench_sglang_formal_32768.py"
    identity = {k: plan[k] for k in PROVIDER_FIELDS} | {
        "accepted_reference_sha256": launch["accepted_reference_sha256"],
        "native_assets_unchanged": launch["native_assets_unchanged"],
        "formal_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    evidence = {"run_id": original["run_id"], "output_tps": audited["formal"]["output_tokens_per_s"],
                "accepted_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    return identity, evidence, output_digests(receipt.parent, formal)


def compare(original, repeat, reference_tools, split):
    sys.path.insert(0, str(reference_tools))
    from analyze_stream_timeline import load_times

    base, before, left = arm(original, split, load_times)
    current, after, right = arm(repeat, split, load_times)
    if base != current or before["run_id"] == after["run_id"]:
        raise ValueError("The repeated run does not match the provider and frozen benchmark configuration")
    if left.keys() != right.keys() or any(left[k][0] != right[k][0] for k in left):
        raise ValueError("Frozen formal prompts differ between repeats")
    return {"scope": "Sequential same-host split repeat, cold 32K/C16 at the same exact inputs. "
                     "Text equality checks repeatability of the streamed output.",
            "split": split, "same_provider_verified": True, "identity": base, "original": before, "repeat": after,
            "identical_streamed_text": sum(left[k][1] == right[k][1] for k in left),
            "compared_streamed_texts": len(left)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "repeat", "reference_tools"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--split", type=int, choices=(22, 5), default=5)
    args = cli.parse_args()
    print(json.dumps(compare(args.original, args.repeat, args.reference_tools, args.split), indent=2))
