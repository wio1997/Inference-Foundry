"""Bind exact owner counts to the selected per-tier runtime without changing other policies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex

BASE_SOURCE = "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769"
SCOPED_SOURCE = "c9878561432789c6d0bfc5e21b8720a0a7c3d27715cfe5f1424d42ec5661951e"
PREPARED_BASE = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
PROFILES = {
    32768: (BASE_SOURCE, 1),
    65536: (SCOPED_SOURCE, 2),
    131072: (BASE_SOURCE, 1),
    262144: (BASE_SOURCE, 1),
}
FUSEEP = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
HELPER = "/sgl-workspace/sglang/python/fuseep_owner_counts.py"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mounts(argv):
    return [(i + 1, argv[i + 1].split(":")) for i, token in enumerate(argv[:-1])
            if token in {"-v", "--volume"}]


def bind(stage, profile, scoped_128=False):
    expected_source, interval = PROFILES[profile]
    if scoped_128:
        if profile != 131072:
            raise ValueError("The alternate scoped recipe is only verified for cold128K")
        expected_source = SCOPED_SOURCE
    path = stage / "launch.sh"
    original = path.read_text()
    args = shlex.split(original)
    if args[:2] != ["docker", "run"] or args.count(IMAGE) != 1:
        raise ValueError("Expected the selected A3 launch")
    if any("SGLANG_NPU_FUSEEP_OWNER_COUNTS=" in part for part in args):
        raise ValueError("The reference already configures owner counts")
    if args.count("SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0") != 1:
        raise ValueError("The reference must keep the prior route workspace setting")
    for option in ("--chunked-prefill-size 32768", f"--prefill-decode-interval {interval}", "--speculative-num-draft-tokens 5"):
        if option not in args[-1]:
            raise ValueError(f"Unexpected reference option: {option}")
    options = mounts(args)
    target = [(i, parts) for i, parts in options if len(parts) >= 2 and parts[1] == FUSEEP]
    if len(target) != 1 or digest(Path(target[0][1][0])) != expected_source:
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
    if expected_source == BASE_SOURCE and digest(candidate) != PREPARED_BASE:
        raise ValueError("Expected the device-probe wrapper")
    if expected_source == SCOPED_SOURCE:
        # The scoped-MegaMoE wrapper contains a distinct verified activation branch.
        # Require a byte-for-byte replay of the pinned transformation.
        from tempfile import TemporaryDirectory
        from prepare_selected_fuseep_owner_count import render

        with TemporaryDirectory(dir=stage) as directory:
            expected = Path(directory) / "fuseep_dsv41.py"
            render(Path(target[0][1][0]), expected)
            if candidate.read_bytes() != expected.read_bytes():
                raise ValueError("The owner-count wrapper changes other scoped routing behavior")
    for source in (candidate, helper):
        compile(source.read_text(), source.name, "exec")
    args[target[0][0]] = f"{candidate}:{FUSEEP}:ro"
    idx = args.index(IMAGE)
    args[idx:idx] = ["-v", f"{helper}:{HELPER}:ro", "-e", "SGLANG_NPU_FUSEEP_OWNER_COUNTS=1"]
    (stage / "launch-before-owner-counts.sh").write_text(original)
    path.write_text(shlex.join(args) + "\n")
    return {
        "input_tokens": profile,
        "source_fuseep_sha256": expected_source,
        "candidate_fuseep_sha256": digest(candidate),
        "candidate_helper_sha256": digest(helper),
        "control_launch_sha256_at_relocated_root": sha256(original.encode()).hexdigest(),
        "candidate_launch_sha256": digest(path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("profile", type=int, choices=tuple(PROFILES))
    parser.add_argument("--scoped-128", action="store_true")
    args = parser.parse_args()
    print(json.dumps(bind(args.stage.resolve(strict=True), args.profile, args.scoped_128), indent=2))
