"""Apply the verified split-five FuseEP provider to the bounded replay trial."""

import hashlib
import json
from pathlib import Path
import shlex
import sys


LIBRARY_ENV = "SGLANG_DSV41_FUSED_MOE_OPAPI="
GUARD_TARGET = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py:ro"
OLD_LIBRARY = "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea"
OLD_GUARD = "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769"
NEW_LIBRARY = "e7e93423e008742f977b3a7e8fbbea50acbd894f1207fc1b44148600bd16960a"
PACKAGE_REVIEW = "3eae9ea3dba3008da00f337f4edce7b22cd39012e38d84f8e0c22013945c24e5"
PACKAGE = "b2e595ad49f445cf1b61afebb612fd6fde9de6af1ed68393dcebd819da8b856e"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare(stage, provider, reviewed):
    if digest(reviewed) != PACKAGE_REVIEW:
        raise ValueError("Unexpected provider pair review")
    proof = json.loads(reviewed.read_bytes())["packages"]["5"]
    if proof["package_sha256"] != PACKAGE:
        raise ValueError("Unexpected split-five device package")

    launch = stage / "launch.sh"
    args = shlex.split(launch.read_text())
    library, = (Path(item.removeprefix(LIBRARY_ENV)) for item in args if item.startswith(LIBRARY_ENV))
    provider_mount = library.parents[2]
    old_library = stage / "runtime" / library.relative_to("/task")
    new_library = provider / library.relative_to(provider_mount)
    if digest(old_library) != OLD_LIBRARY or digest(new_library) != NEW_LIBRARY:
        raise ValueError("Unexpected original or replacement FuseEP provider library")
    kernel_digests = {}
    for name, value in proof["image_kernel_digests"].items():
        actual, = provider.rglob(name)
        if digest(actual) != value:
            raise ValueError(f"Unexpected split-five device object: {name}")
        kernel_digests[str(provider_mount / actual.relative_to(provider))] = value

    guard_index, = [i for i, arg in enumerate(args) if i and args[i-1] == "-v" and arg.endswith(":" + GUARD_TARGET)]
    original = Path(args[guard_index].partition(":")[0])
    if digest(original) != OLD_GUARD:
        raise ValueError("Unexpected FuseEP Python guard")
    code = original.read_text()
    marker = f"_PROVIDER_SHA256 = '{OLD_LIBRARY}'"
    if code.count(marker) != 1:
        raise ValueError("Expected one provider digest guard")
    replacement = code.replace(marker, f"_PROVIDER_SHA256 = '{NEW_LIBRARY}'")
    compile(replacement, original.name, "exec")
    guard = stage / "fuseep_split5_guard.py"
    guard.write_text(replacement)
    args[guard_index] = f"{guard}:{GUARD_TARGET}"
    position = args.index("--entrypoint")
    args[position:position] = ["-v", f"{provider}:{provider_mount}:ro"]
    launch.write_text(shlex.join(args) + "\n")

    review = stage / "launch-review.json"
    document = json.loads(review.read_bytes())
    document["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(document, indent=2) + "\n")
    return {
        "variants": {"5": {"provider_container_library": str(library), "provider_library_sha256": NEW_LIBRARY,
                           "provider_device_objects": kernel_digests, "guard_sha256": digest(guard),
                           "provider_package_sha256": PACKAGE}},
        "unchanged_replay_and_refill_code": True,
    }


if __name__ == "__main__":
    print(json.dumps(prepare(*(Path(value).resolve(strict=True) for value in sys.argv[1:])), indent=2))
