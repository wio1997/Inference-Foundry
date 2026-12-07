"""Resume the original xLLM native build using the completed kernel package."""

import argparse
import ast
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution


SOURCE_REVISION = "217832057ee9875124bdb4f09bb7837378b20ef5"
CURRENT_SOURCE_REVISION = "2437a395e2840fe7bed127babf34f5817d3fe5d6"
OPERATOR_REVISION = "8bd2b014c38fec33ecf14dd33e05e8ad792ec5c8"
KERNEL_ARTIFACTS = {
    "xllm_kernel/_atb.so": "c4b57f7d2317537b99d1c243675f44b5c47b2c23deb68e7481ba022205742483",
    "xllm_kernel/ascendc_opp/xllm_kernel/op_api/lib/libcust_opapi.so":
        "2c2a03ed468a9fe0fab6cf06430ab71d38e861b62f96adfb83c7e47992bd929d",
}


def build_options(log):
    marker = "CMake Args: "
    with log.open(errors="replace") as stream:
        matched = [line.split(marker, 1)[1].strip() for line in stream if marker in line]
    if len(matched) != 1:
        raise ValueError("Expected one set of CMake arguments from the original build")
    options = ast.literal_eval(matched[0])
    if not isinstance(options, list) or not all(isinstance(option, str) for option in options):
        raise ValueError("Unexpected CMake option format")
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_log", type=Path)
    parser.add_argument("--recorded-kernel-hashes", type=Path,
                        help="Hashes of the kernel package emitted before the current mainline CMake failure")
    args = parser.parse_args()
    source = Path.cwd()
    current = args.recorded_kernel_hashes is not None
    expected_head = CURRENT_SOURCE_REVISION if current else SOURCE_REVISION
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != expected_head:
        raise ValueError(f"Unexpected xLLM source revision: {head}")

    cmake_args = build_options(args.build_log)
    variables = dict(option[2:].split("=", 1) for option in cmake_args if option.startswith("-D") and "=" in option)
    output = Path(variables["CMAKE_RUNTIME_OUTPUT_DIRECTORY"]).resolve()
    if output != Path(variables["CMAKE_LIBRARY_OUTPUT_DIRECTORY"]).resolve() or not output.is_relative_to(source / "build"):
        raise ValueError("CMake outputs must use the original package directory")
    if variables["DEVICE_TYPE"] != "USE_NPU" or variables["DEVICE_ARCH"] != "ARM":
        raise ValueError("Expected the original ARM64 Ascend NPU build")
    artifacts = KERNEL_ARTIFACTS
    if current:
        artifacts = json.loads(args.recorded_kernel_hashes.read_bytes())
        if set(artifacts) != set(KERNEL_ARTIFACTS) or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in artifacts.values()):
            raise ValueError("Unexpected current kernel hash manifest")
        if os.getenv("CARGO_NET_OFFLINE") != "true":
            raise ValueError("The current CMake retry requires the verified offline Cargo cache")
    for file, expected in artifacts.items():
        artifact = output.parent / file
        with artifact.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Packaged NPU kernel differs from the verified build: {artifact}")

    sys.path.insert(0, str(source))
    setup = runpy.run_path(str(source / "setup.py"))
    setup["set_npu_envs"]()
    environment = os.environ.copy()
    if not current:
        vendor = Path(os.environ["ASCEND_OPP_PATH"]) / "vendors/custom_xllm_math"
        if (vendor / ".xllm_ops_git_head").read_text().strip() != OPERATOR_REVISION:
            raise ValueError("The installed NPU operator package differs from the verified build")
        environment["XLLM_OPS_GIT_HEAD_CACHED"] = OPERATOR_REVISION
    jobs = int(environment.get("MAX_JOBS", "24"))
    environment["VCPKG_MAX_CONCURRENCY"] = str(jobs)
    environment.setdefault("OPS_CPU_NUMBER", str(jobs))
    setup["configure_ccache"](environment)

    command = setup["ExtBuild"](Distribution())
    command.device = "npu"
    command.arch = "arm"
    command.force_dependencies = not current
    print("Resuming the original CMake targets with the verified kernel package", flush=True)
    command.build_cmake_targets(setup["CMakeExtension"]("xllm", "xllm/"), cmake_args,
                                ["--config", variables["CMAKE_BUILD_TYPE"], f"-j{jobs}"],
                                environment, str(output))


if __name__ == "__main__":
    main()
