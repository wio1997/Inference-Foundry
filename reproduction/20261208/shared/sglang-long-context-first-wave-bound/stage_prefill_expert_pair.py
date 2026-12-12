"""Reuse the EP16 launcher and its measured 2,048-row routing fixture."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile


DRIVER_SHA = "fd5477fa53b73966ee0e645dc44f6c23f28796e760eb64d1c1795a46ec4da4f7"
FIXTURE_SHA = "31b922e5561171ebf0302e0b9dd2d6eb32f56f4b2c14130f0ce8e5bd535e995d"
DRIVER = "probe_fuseep_route_and_arrival.py"
FIXTURE = "layer9-native-repeat-fixture.json"
LAUNCH = "run_fuseep_route_and_arrival.sh"
LAUNCH_SHA = "5b620aaba617c1dd5344acd231b5a3acd3b051c4f97bec900a95d309ccebde65"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def explicit_launcher(launcher):
    anchor = 'for input in "${fixtures[@]}"; do\n'
    assert launcher.count(anchor) == 1
    launcher = launcher.replace(anchor, '''devices=()
for device in {0..15}; do
    devices+=(--device "/dev/davinci$device")
done
devices+=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
''' + anchor)
    for old, new in (
        ("--runtime ascend", '--runtime runc --privileged "${devices[@]}"'),
        ("ASCEND_VISIBLE_DEVICES=", "ASCEND_RT_VISIBLE_DEVICES="),
        ('-v "$incumbent:/ref:ro"', '-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro '
                                  '-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro '
                                  '-v /usr/local/dcmi:/usr/local/dcmi:ro '
                                  '-v /etc/ascend_install.info:/etc/ascend_install.info:ro '
                                  '-v "$incumbent:/ref:ro"'),
    ):
        assert launcher.count(old) == 1
        launcher = launcher.replace(old, new)
    return launcher


def prepare(stage, historical, shared, acquire, explicit_devices=False, bounded_receive=False):
    assert not any(stage.iterdir())
    assert digest(historical / DRIVER) == DRIVER_SHA and digest(historical / FIXTURE) == FIXTURE_SHA
    source = (historical / DRIVER).read_text()
    before = '    if case.get("probe_kind") == "placement_numerics":\n'
    assert source.count(before) == 1
    probe_kind, probe_source = (
        ("bounded_receive", "compare_prefill_receive_waves") if bounded_receive
        else ("prefill_kernel_pair", "compare_prefill_expert_kernels")
    )
    source = source.replace(before, f'''    if case.get("probe_kind") == "{probe_kind}":
        from {probe_source} import compare as compare_prefill

        result = compare_prefill(case, rank, name, device, restore_with_placement)
    elif case.get("probe_kind") == "placement_numerics":
''')
    compile(source, DRIVER, "exec")
    (stage / DRIVER).write_text(source)
    fixture = json.loads((historical / FIXTURE).read_bytes())
    assert fixture["batch_tokens"] == [8192] * 4 and len(fixture["ranks"]) == 16
    assert all(rank["active_rows"] == rank["source_rows"] == 2048 for rank in fixture["ranks"])
    fixture["probe_kind"] = probe_kind
    (stage / "large-prefill-kernel-fixture.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    launch = historical / LAUNCH
    assert digest(launch) == LAUNCH_SHA
    (stage / LAUNCH).write_text(explicit_launcher(launch.read_text()) if explicit_devices else launch.read_text())
    for path in (
        historical / "probe_fuseep_placement_numerics.py",
        historical / "probe_native_tail_moe_repeat.py",
        historical / "rebuild_fuseep_route_fixture.py",
        shared / "clone3_compat_exec.py",
        shared / "run_compact_probe_ranks.py",
        acquire,
        Path(__file__).with_name(probe_source + ".py"),
    ):
        copyfile(path, stage / path.name)
    manifest = {path.name: digest(path) for path in sorted(stage.iterdir())}
    (stage / "SHA256SUMS").write_text("".join(f"{value}  {name}\n" for name, value in manifest.items()))
    return {"scope": "Captured cold 128K routing histogram. Timed with common synthetic W8A8 weights and activations.",
            "source_driver_sha256": DRIVER_SHA, "source_routing_fixture_sha256": FIXTURE_SHA,
            "explicit_devices": explicit_devices, "probe_kind": probe_kind, "inputs": manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "historical", "shared", "acquire"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--explicit-devices", action="store_true")
    parser.add_argument("--bounded-receive", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args)), indent=2))
