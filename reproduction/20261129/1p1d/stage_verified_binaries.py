"""将与归档 SHA 匹配的算子工件安装到已准备的运行目录。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


PROVIDERS = (
    "compat/vendor_strict_host_g2",
    "compat/candidate_build_g8/lib",
    "compat/rope_build_core5_g1/lib",
    "compat/router_build_current_g2/lib",
    "continuation_G58_provider_isolation_20261115/provider4/custom_transformer",
    "continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so",
)


def validate(runtime, pins):
    for rel, expected in pins.items():
        assert hashlib.sha256((runtime / rel).read_bytes()).hexdigest() == expected, rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-runtime", type=Path, required=True)
    parser.add_argument("--target-runtime", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source_runtime.resolve(), args.target_runtime.resolve()
    assert source != target
    assert json.loads((target / "assets-state.json").read_text())["phase"] == "assets_prepared"
    reproduction = Path(__file__).resolve().parents[2]
    legacy = json.loads((reproduction / "20261116/binary-manifest.json").read_text())
    pins = {item["path"]: item["measured_sha256"] for item in legacy}
    pins.update(json.loads((reproduction / "20261128/replacement-sha256.json").read_text()))
    validate(source, pins)
    for rel in PROVIDERS:
        src, dst = source / rel, target / rel
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    validate(target, pins)
    (target / "pinned-binary-verification.json").write_text(json.dumps({"matches": len(pins), "sha256": pins}, indent=2) + "\n")
    print(f"{len(pins)} 个二进制工件通过 SHA-256 核对")


if __name__ == "__main__":
    main()
