"""Build an EP16 Decode probe from the previously exercised A3 launcher."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copy2


INPUTS = {
    "run_deepinfer_w8_ccl56_probe.sh": "29311750dca1ef5ba671440ffe21d9dcea32f0a8ffc03edb8c43926266b96cc2",
    "moe_native_w8_prefill.py": "ee89b5a9341e6d5849d60333e0c13b188bb1d0e0f36f2d14ca23627ffebbef40",
    "probe_deepinfer_w8_prefill_memory_bounded.py": "865532b448aec0440f14555fe75649a78bce1bf53d9f67db08f1cc7c624ee763",
    "probe_xllm_fused_ep.py": "f03cb24698c8a481c9915cb8fee183dc2ac29fa569136c8cc198f05f388f1e26",
    "xllm_fused_ep_layout.py": "114659db6178b778f1bf663b81ba468f735b95d7edeefdb783d0721b02ba4d67",
}


def edit(code, replacements):
    for source, target in replacements.items():
        if code.count(source) != 1:
            raise ValueError(f"Missing unique probe anchor {source}")
        code = code.replace(source, target, 1)
    return code


def stage(source, output):
    names = ["probe_deepinfer_w8_decode_graph.py"]
    for name, digest in INPUTS.items():
        path = source / name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Previous probe input changed: {name}")
        if name.endswith(".sh"):
            name = "run_deepinfer_w8_decode_graph_probe.sh"
            script = edit(raw.decode(), {
                "task18-deepinfer-w8-ccl56-": "task18-deepinfer-w8-decode-",
                "/test/probe_deepinfer_w8_prefill_memory_bounded.py": "/test/probe_deepinfer_w8_decode_graph.py",
            })
            (output / name).write_text(script)
        elif name == "moe_native_w8_prefill.py":
            script = edit(raw.decode(), {
                "self.fragments = 4": "self.fragments = 1",
                "self.hccl_buffer_mib = 56": "self.hccl_buffer_mib = 72",
            })
            compile(script, name, "exec")
            (output / name).write_text(script)
        else:
            copy2(path, output / name)
        names.append(name)
    manifest = "".join(f"{sha256((output / name).read_bytes()).hexdigest()}  {name}\n" for name in names)
    (output / "inputs.sha256").write_text(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
