"""Compile the upstream QLI V3 Torch registrations as a single probe library."""

from pathlib import Path
import sysconfig

from torch.utils.cpp_extension import load


root = Path("/work/source/xllm-kernel")
npu = Path(sysconfig.get_path("purelib")) / "torch_npu"
cann = Path("/usr/local/Ascend/ascend-toolkit/latest")
glog = Path("/glog")
logging_libraries = [glog / "lib/libglog.a", glog / "lib/libgflags.a"]
assert all(library.is_file() for library in logging_libraries)
load(
    name="qli_v3_probe",
    sources=[str(root / "csrc/npu/deepseek_v41_quant_indexer.cpp")],
    build_directory="/work/probe-bridge",
    extra_include_paths=[str(path) for path in (
        root, npu / "include", npu / "include/third_party/op-plugin", cann / "include", glog / "include",
    )],
    extra_cflags=["-O2", "-fvisibility=hidden", "-fvisibility-inlines-hidden"],
    extra_ldflags=[f"-L{npu / 'lib'}", f"-Wl,-rpath,{npu / 'lib'}", "-ltorch_npu",
                   *map(str, logging_libraries), "-Wl,--exclude-libs,libglog.a:libgflags.a", "-ldl"],
    is_python_module=False,
    verbose=True,
)
