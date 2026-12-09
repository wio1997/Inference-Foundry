"""Bind the verified owner-count implementation to the selected cold32K launcher."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex

SOURCE = "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769"
CANDIDATE = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
FUSEEP = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
HELPER = "/sgl-workspace/sglang/python/fuseep_owner_counts.py"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mounts(argv):
    return [(i + 1, argv[i + 1].split(":")) for i, token in enumerate(argv[:-1])
            if token in {"-v", "--volume"}]


def bind(stage):
    path = stage / "launch.sh"
    original = path.read_text()
    args = shlex.split(original)
    if args[:2] != ["docker", "run"] or args.count(IMAGE) != 1:
        raise ValueError("Expected the selected A3 launch")
    if any("SGLANG_NPU_FUSEEP_OWNER_COUNTS=" in part for part in args):
        raise ValueError("The reference already configures owner counts")
    if args.count("SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0") != 1:
        raise ValueError("The reference must keep the prior route workspace setting")
    for option in ("--chunked-prefill-size 32768", "--prefill-decode-interval 1", "--speculative-num-draft-tokens 5"):
        if option not in args[-1]:
            raise ValueError(f"Unexpected reference option: {option}")
    options = mounts(args)
    target = [(i, parts) for i, parts in options if len(parts) >= 2 and parts[1] == FUSEEP]
    if len(target) != 1 or digest(Path(target[0][1][0])) != SOURCE:
        raise ValueError("Expected the measured FuseEP wrapper")
    tracer = next((x.split("=", 1)[1] for x in args if x.startswith("SGLANG_G95_ROUTE_CAPTURE_DIR=")), None)
    if tracer is not None:
        candidates = [(len(Path(parts[1]).parts), Path(parts[0]) / Path(tracer).relative_to(parts[1]))
                      for _, parts in options if len(parts) >= 2 and Path(tracer).is_relative_to(parts[1])]
        if not candidates or (max(candidates)[1] / "ARMED").is_file():
            raise ValueError("The per-expert diagnostic must be inactive")
    paths = next(x.split("=", 1)[1].split(":") for x in args if x.startswith("PYTHONPATH="))
    if str(Path(HELPER).parent) not in paths:
        raise ValueError("The owner-count helper would not be importable")

    candidate = stage / "owner-count-overlay/fuseep_dsv41.py"
    helper = stage / "owner-count-overlay/fuseep_owner_counts.py"
    if digest(candidate) != CANDIDATE:
        raise ValueError("Expected the device-probe wrapper")
    for source in (candidate, helper):
        compile(source.read_text(), source.name, "exec")
    args[target[0][0]] = f"{candidate}:{FUSEEP}:ro"
    idx = args.index(IMAGE)
    args[idx:idx] = ["-v", f"{helper}:{HELPER}:ro", "-e", "SGLANG_NPU_FUSEEP_OWNER_COUNTS=1"]
    (stage / "launch-before-owner-counts.sh").write_text(original)
    path.write_text(shlex.join(args) + "\n")
    return {
        "source_fuseep_sha256": SOURCE,
        "candidate_fuseep_sha256": CANDIDATE,
        "candidate_helper_sha256": digest(helper),
        "control_launch_sha256_at_relocated_root": sha256(original.encode()).hexdigest(),
        "candidate_launch_sha256": digest(path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    print(json.dumps(bind(parser.parse_args().stage.resolve(strict=True)), indent=2))
