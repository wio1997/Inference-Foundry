"""Bind one proven provider package to the qualified owner-count SGLang recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex

ORIGINAL_API = "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea"
PAIR_API = "e7e93423e008742f977b3a7e8fbbea50acbd894f1207fc1b44148600bd16960a"
OWNER_SOURCES = {
    32768: "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30",
    65536: "bef1dc75d2f41048e8a30e4d9c1240ac67b104fe6b7a6862404ed4d60cb09a88",
}
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
WRAPPER = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
NAMES = ("17df546b46e1ea56007584fac7e6f429", "de54a9f3b8398c214d5562aa327d0e29",
         "fc6ca5e719791250fe17f077893fe681")
PACKAGES = {
    22: ("e55bbd7167c943b8214ff4a4bfa18a05482407cbca81f66638f64c9268f3fb66", (
        "72eb01afebc811c5ede44683ba12fb2b7f761969afb52505cee6d2502425f275",
        "20d4494534b6725a2f083c3dd52e02429759192dde1b83833106b13e427fc24e",
        "ff73c0e1906eb3d24de07d868bb77648eef45035edd934393386054e7054651d",
    )),
    5: ("b2e595ad49f445cf1b61afebb612fd6fde9de6af1ed68393dcebd819da8b856e", (
        "48dad62807d1e243eb2b5bd062b7f8ce7caacdc7a34bf2deade0ccf583cffb33",
        "be4f6c5e2c6fc95accc4c223f29c03b43f853fa7fc623b314f9eb4045646ca16",
        "c2157e9e3b1042d8a00756709c5d0b6aa205f6ea1ec7a536a9b735aafe42b6b7",
    )),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind(reference_launch, package, provider, output, split, profile=32768):
    package_sha, object_hashes = PACKAGES[split]
    if digest(package) != package_sha or digest(provider / "op_api/lib/libcust_opapi.so") != PAIR_API:
        raise ValueError("Provider package or API differs from the measured two-arm build")
    for stem, value in zip(NAMES, object_hashes):
        files = list(provider.rglob(f"DispatchFFNCombine_{stem}.o"))
        if len(files) != 1 or digest(files[0]) != value:
            raise ValueError("A packaged dispatch device object changed")

    raw = reference_launch.read_bytes()
    args = shlex.split(raw.decode())
    if args.count(IMAGE) != 1 or args.count("SGLANG_NPU_FUSEEP_OWNER_COUNTS=1") != 1:
        raise ValueError("Expected the measured owner-count runtime")
    op = Path(next(x.split("=", 1)[1] for x in args if x.startswith("SGLANG_DSV41_FUSED_MOE_OPAPI=")))
    if not op.is_relative_to("/task") or op.name != "libcust_opapi.so":
        raise ValueError("Unexpected active provider path")
    provider_mount = op.parents[2]
    wrapper, = [(index, Path(arg.split(":", 1)[0])) for index, arg in enumerate(args)
                if arg.endswith(f":{WRAPPER}:ro")]
    index, source = wrapper
    if digest(source) != OWNER_SOURCES[profile]:
        raise ValueError("The original owner-count guard changed")
    original = source.read_text()
    before = f"_PROVIDER_SHA256 = '{ORIGINAL_API}'"
    if original.count(before) != 1:
        raise ValueError("Original provider pin differs")
    patched = original.replace(before, f"_PROVIDER_SHA256 = '{PAIR_API}'")
    output.mkdir()
    guard = output / "fuseep_dsv41.py"
    compile(patched, str(guard), "exec")
    guard.write_text(patched)
    args[index] = f"{guard}:{WRAPPER}:ro"
    entry = args.index(IMAGE)
    args[entry:entry] = ["-v", f"{provider}:{provider_mount}:ro"]
    launch = output / "launch.sh"
    launch.write_text(shlex.join(args) + "\n")
    return {"split": split, "reference_launch_sha256": sha256(raw).hexdigest(),
            "package_sha256": package_sha, "provider_api_sha256": PAIR_API,
            "guard_sha256": digest(guard), "launch_fixture_sha256": digest(launch)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_launch", "package", "provider", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("split", type=int, choices=tuple(PACKAGES))
    parser.add_argument("--profile", type=int, default=32768, choices=tuple(OWNER_SOURCES))
    args = parser.parse_args()
    out = bind(args.reference_launch.resolve(strict=True), args.package, args.provider.resolve(strict=True),
               args.output.resolve(), args.split, args.profile)
    print(json.dumps(out, indent=2))
