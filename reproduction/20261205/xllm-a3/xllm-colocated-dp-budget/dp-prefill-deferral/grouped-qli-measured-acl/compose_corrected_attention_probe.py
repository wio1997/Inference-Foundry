"""Reuse the device lease runner with independent QLI and Sparse MLA processes."""

import argparse
from pathlib import Path


DEVICES = (0, 1, 2, 3, 4, 5, 7)


def compose(source, physical_devices=(0,), login_shell=False):
    selection = "for physical in 0 1 2 3 4 5 7; do"
    trace = "    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device"
    for anchor in (selection, trace):
        if source.count(anchor) != 1:
            raise ValueError(f"Missing measured device runner anchor {anchor}")
    if not physical_devices or len(set(physical_devices)) != len(physical_devices):
        raise ValueError("Provide distinct physical devices from the supported pool")
    if any(device not in DEVICES for device in physical_devices):
        raise ValueError("The physical devices must stay in the proven pool")
    choices = " ".join(map(str, physical_devices))
    source = source.replace(selection, f"for physical in {choices}; do")
    source = source.replace(trace, trace + " -e ASCEND_GLOBAL_LOG_LEVEL=1")
    start = source.index("        python3 -B /probe/probe_xllm_v41_attention_binding_device.py")
    stop = source.index("    ' >device-probe.container.log", start)
    body = '''        binding=/probe/native-build/task18_xllm_v41_attention.so
        qli=0
        mla=0
        python3 -B /probe/probe_grouped_qli.py /probe/source/xllm/python/attention/csa2_attention.py \\
            --binding "$binding" >/probe/grouped-qli.jsonl 2>/probe/grouped-qli.stderr || qli=$?
        printf "%s\\n" "$qli" >/probe/grouped-qli.exit
        python3 -B /probe/probe_xllm_v41_attention_binding_device.py "$binding" \\
            >/probe/sparse-mla.json 2>/probe/sparse-mla.stderr || mla=$?
        printf "%s\\n" "$mla" >/probe/sparse-mla.exit
        (( qli == 0 && mla == 0 ))
'''
    launch = source[:start] + body + source[stop:]
    if login_shell:
        anchor = '--entrypoint /bin/bash "$image" -c'
        if launch.count(anchor) != 1:
            raise ValueError("Expected one container shell invocation")
        launch = launch.replace(anchor, '--entrypoint /bin/bash "$image" -lc', 1)
    return launch


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measured_runner", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--physical-devices", type=int, nargs="+", choices=DEVICES, default=[0])
    cli.add_argument("--login-shell", action="store_true")
    args = cli.parse_args()
    with args.output.open("x") as out:
        out.write(compose(args.measured_runner.read_text(), args.physical_devices, args.login_shell))
