"""Use the existing SGLang A3 routed MegaMoE only at the eager target Prefill boundary."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

EXPECTED_HELPER = "42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"
EXPECTED_STARTUP = "1edf0efd4debd22d7ffba9fb9210a38a7d9814730383d0a0e5fe3e0090288789"
EXPECTED_FUSEEP = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
OPTION = "SGLANG_DSV41_ROUTED_PREFILL_ONLY=1"
INITIALIZE = "SGLANG_DSV41_ROUTED_MEGA_MOE=1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Original routed MegaMoE source no longer has the expected anchor")
    return text.replace(anchor, replacement, 1)


def generate_helper(text):
    text = replace(text, "import torch\n", "import os\n\nimport torch\n")
    text = replace(text, "CLAMP = 10.0\n", '''CLAMP = 10.0
PREFILL_ONLY = os.environ.get("SGLANG_DSV41_ROUTED_PREFILL_ONLY") == "1"
_prefill_logged = False
''')
    text = replace(text, "        rows = max(1, max(global_tokens))\n", '''        if PREFILL_ONLY:
            from sglang.srt.layers.dp_attention import get_is_extend_in_batch

            if not get_is_extend_in_batch() or max(global_tokens) <= 128:
                return 0
            # The selected FuseEP entry already bounds the actual local rows
            # to 2048. Four-DP metadata describes unsharded rows, so the
            # common dispatch shape may safely be capped at the context size.
            return min(MAX_ROWS, max(global_tokens))
        rows = max(1, max(global_tokens))
''')
    text = replace(text, "        return output[:rows].masked_fill(~active[:rows, None], 0)\n", '''        global _prefill_logged
        if PREFILL_ONLY and dispatch_rows is not None and not _prefill_logged:
            group = get_parallel().moe_ep_group.device_group
            print(f"TASK18_NATIVE_PREFILL_HIT rank={group.rank()} logical_rows={rows} "
                  f"physical_rows={dispatch_rows}", flush=True)
            _prefill_logged = True
        return output[:rows].masked_fill(~active[:rows, None], 0)
''')
    # The existing startup comparison invokes the adapter without a runtime
    # dispatch shape and cannot count as a Prefill hit.
    text = replace(text, "        dispatch_rows = max(1, rows) if dispatch_rows is None else dispatch_rows\n", '''        runtime_shape = dispatch_rows is not None
        dispatch_rows = max(1, rows) if dispatch_rows is None else dispatch_rows
''')
    text = text.replace("PREFILL_ONLY and dispatch_rows is not None and not _prefill_logged",
                        "PREFILL_ONLY and runtime_shape and not _prefill_logged", 1)
    return text


def find_mount(args, suffix):
    found, = (arg for arg in args if arg.endswith(suffix))
    return Path(found.split(":", 1)[0])


def prepare(stage):
    with (stage / "formal.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (stage / "formal.phase").exists():
            raise ValueError("The isolated arm has already started")
        launch = stage / "launch.sh"
        args = shlex.split(launch.read_text())
        helper = find_mount(args, "/sglang_mega_moe_routed.py:ro")
        startup = find_mount(args, "/a3_fuseep_startup.py:ro")
        fuseep = find_mount(args, "/fuseep_dsv41.py:ro")
        if (digest(helper), digest(startup), digest(fuseep)) != (EXPECTED_HELPER, EXPECTED_STARTUP, EXPECTED_FUSEEP):
            raise ValueError("The control source is different from the measured C32 route")
        if INITIALIZE in args or OPTION in args or not helper.is_relative_to(stage):
            raise ValueError("Expected a fresh FuseEP-only control")
        source = generate_helper(helper.read_text())
        compile(source, str(helper), "exec")
        helper.write_text(source)
        image = args.index("sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517")
        args[image:image] = ["-e", INITIALIZE, "-e", OPTION]
        launch.write_text(shlex.join(args) + "\n")
        review = stage / "launch-review.json"
        receipt = json.loads(review.read_bytes())
        receipt["formal_launch_sha256"] = digest(launch)
        review.write_text(json.dumps(receipt, indent=2) + "\n")
        names = {"launch.sh", "launch-review.json", helper.relative_to(stage).as_posix()}
        manifest = stage / "inputs.sha256"
        entries = [line.split(maxsplit=1) for line in manifest.read_text().splitlines()]
        all_names = {name for _, name in entries}
        if not {"launch.sh", "launch-review.json"} <= all_names:
            raise ValueError("Expected launcher and review manifest entries")
        if helper.relative_to(stage).as_posix() not in all_names:
            entries.append((digest(helper), helper.relative_to(stage).as_posix()))
        manifest.write_text("".join(f"{digest(stage/name) if name in names else sha}  {name}\n" for sha,name in entries))
        subprocess.run(["bash", "-n", str(launch)], check=True)
        subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=stage, check=True)
    return {"helper_sha256": digest(helper), "inputs_sha256": digest(manifest),
            "launch_sha256": digest(launch), "scope": "Eager target Prefill only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    opts = parser.parse_args()
    print(json.dumps(prepare(opts.stage.resolve(strict=True)), indent=2))
