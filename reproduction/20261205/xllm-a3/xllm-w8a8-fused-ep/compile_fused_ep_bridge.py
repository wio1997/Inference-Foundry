"""Compile the isolated Torch entry point against the fixed CANN runtime."""

from pathlib import Path
import sysconfig

from torch.utils.cpp_extension import load


stage = Path("/work")
source = stage / "source/xllm-kernel"
torch_npu = Path(sysconfig.get_path("purelib")) / "torch_npu"
cann = Path("/usr/local/Ascend/ascend-toolkit/latest")
glog = Path("/glog")
libraries = [glog / "lib/libglog.a", glog / "lib/libgflags.a"]
assert all(path.is_file() for path in libraries)
build = stage / "bridge"
build.mkdir(exist_ok=True)
load(
    name="task18_xllm_fused_ep",
    sources=[str(stage / "fused_ep_bridge.cpp")],
    build_directory=str(build),
    extra_include_paths=[str(path) for path in (
        source, torch_npu / "include", torch_npu / "include/third_party/op-plugin",
        cann / "include", glog / "include",
    )],
    extra_cflags=["-O2", "-fvisibility=hidden", "-fvisibility-inlines-hidden"],
    extra_ldflags=[f"-L{torch_npu / 'lib'}", f"-Wl,-rpath,{torch_npu / 'lib'}",
                   "-ltorch_npu", *map(str, libraries), "-Wl,--exclude-libs,libglog.a:libgflags.a", "-ldl"],
    is_python_module=False,
    verbose=True,
)
