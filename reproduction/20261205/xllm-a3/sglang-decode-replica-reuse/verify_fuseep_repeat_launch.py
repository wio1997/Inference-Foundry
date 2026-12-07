"""Match effective launch arguments and short outputs for a same-provider repeat."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex


def read(path):
    return json.loads(path.read_bytes())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def arm(stage, split):
    directory = stage / f"split-{split}"
    plan = read(stage / "launch-preflight.json")["variants"][str(split)]
    launched = (directory / "launch.sh").read_bytes()
    if sha256(launched) != plan["launch_sha256"]:
        raise ValueError("The launch differs from its prepared argv")
    runtime = (directory / "runtime.path").read_text().strip()
    name = (directory / "name").read_text().strip()
    args = shlex.split(launched.decode())
    destination = str(Path(plan["provider_container_library"]).parents[2])
    suffix = f":{destination}:ro"
    provider, = (arg.removesuffix(suffix) for arg in args if arg.endswith(suffix))
    normalized = [arg.replace(provider, "<PROVIDER>").replace(runtime, "<RUNTIME>").replace(name, "<CONTAINER>")
                  for arg in args]
    provider_identity = read(directory / "provider-mapped.json")
    if (provider_identity["mapped_processes"] != 16 or provider_identity["provider_sha256"] != plan["provider_library_sha256"]
            or provider_identity["device_objects"] != plan["provider_device_objects"]):
        raise ValueError("Expected the provider hashes mapped on 16 serving processes")
    smoke = (directory / "prefill-smoke.json").read_bytes()
    fixed = json.loads(smoke)
    if len(fixed) != 4 or any(row["usage"]["completion_tokens"] != 16 for row in fixed):
        raise ValueError("Expected four valid 16-token smoke responses")
    text = [sha256(row["choices"][0]["text"].encode()) for row in fixed]
    return normalized, plan, sha256(smoke), text


def compare(before, after, split):
    control, candidate = (arm(stage, split) for stage in (before, after))
    if control[0] != candidate[0]:
        raise ValueError("Different actual serving launch arguments")
    for key in ("provider_library_sha256", "provider_device_objects", "provider_package_sha256"):
        if control[1][key] != candidate[1][key]:
            raise ValueError(f"Different {key}")
    return {"scope": "The same cold repeat launch with only bind source paths and container names normalized. "
                     "Four fixed short responses checked separately from formal performance.",
            "split": split, "same_effective_launch": True,
            "normalized_argv_sha256": sha256(json.dumps(control[0]).encode()),
            "provider_library_sha256": control[1]["provider_library_sha256"],
            "original_smoke_receipt_sha256": control[2], "repeat_smoke_receipt_sha256": candidate[2],
            "identical_short_text": sum(a == b for a, b in zip(control[3], candidate[3])),
            "compared_short_texts": 4}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("repeat", type=Path)
    cli.add_argument("--split", type=int, choices=(22, 5), default=5)
    args = cli.parse_args()
    print(json.dumps(compare(args.original, args.repeat, args.split), indent=2))
