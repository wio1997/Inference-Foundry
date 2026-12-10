"""Stage sampled QLI events on the selected 256K diagnostic launch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from prepare_cold128_dynamic_tokenizer import FLAG, stage


REFERENCE = "1142674ea25bee82d40a89370f69ea12c34155b8d87de37ce2f7ec5bcaac4293"
WRAPPER = "runtime/combined_qli/qli_virtual_pages.py"
EVENT_SWITCH = "SGLANG_QLI_VIRTUAL_PAGES_RECEIPTS_DIR=/task/qli-runtime-budget"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected QLI diagnostic source anchor {old[:87]!r}")
    return text.replace(old, new, 1)


def add_probe(path):
    assert digest(path) == REFERENCE
    text = path.read_text()
    text = replace_one(text, "import os\n", "import os\nimport time\n")
    text = replace_one(text, "_RANK_RECEIPTS = {}\n", "_RANK_RECEIPTS = {}\n_BUDGET_SERIAL = Counter()\n")
    text = replace_one(
        text, "        output_width = 576 if _CUTOFF_GUARD else topk\n",
        """        measuring = bool(_RECEIPTS) and partition.tp_rank in (0, 4, 8, 12)
        events = None
        if measuring:
            key = (partition.tp_rank, plan.causal_end // 16384, self.last_reused)
            _BUDGET_SERIAL[key] += 1
            if _BUDGET_SERIAL[key] % 16 == 1:
                events = tuple(torch.npu.Event(enable_timing=True) for _ in range(3))
                events[0].record()
        output_width = 576 if _CUTOFF_GUARD else topk
""",
    )
    text = replace_one(
        text, "        _, _, state, metadata = self.cached\n        selected, _, _ = partition.bindings.qli(\n",
        "        _, _, state, metadata = self.cached\n        if events:\n"
        "            events[1].record()\n        selected, _, _ = partition.bindings.qli(\n",
    )
    text = replace_one(
        text, "        groups = []\n        if _CUTOFF_GUARD:\n",
        "        if events:\n            events[2].record()\n        groups = []\n        if _CUTOFF_GUARD:\n",
    )
    text = replace_one(
        text, '            if _RECEIPTS:\n                event = {\n                    "global_end":',
        '            if measuring:\n                event = {\n'
        '                    "wall_ns": time.time_ns(), "global_end":',
    )
    text = replace_one(
        text, '                with (Path(_RECEIPTS) / f"guard-rank-{partition.tp_rank}.jsonl").open("a") as out:\n',
        '                if events and events[2].query():\n'
        '                    event["stream_materialize_ms"] = events[0].elapsed_time(events[1])\n'
        '                    event["stream_native_score_ms"] = events[1].elapsed_time(events[2])\n'
        '                with (Path(_RECEIPTS) / f"guard-rank-{partition.tp_rank}.jsonl").open("a") as out:\n',
    )
    compile(text, str(path), "exec")
    return text


def prepare(control, candidate):
    binding = stage(control, candidate, 262144)
    overlay = candidate / WRAPPER
    overlay.write_text(add_probe(overlay))
    (candidate / "runtime/qli-runtime-budget").mkdir()
    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    initial = shlex.split((control / "launch.sh").read_text())[-1]
    assert args[-1] == f"{initial} {FLAG}"
    args[-1] = initial
    assert not any(arg.startswith("SGLANG_QLI_VIRTUAL_PAGES_RECEIPTS_DIR=") for arg in args)
    image, = (i for i, v in enumerate(args) if len(v) == 71 and v.startswith("sha256:"))
    args[image:image] = ["-e", EVENT_SWITCH]
    name = "task18-sglang-cold256-qli-budget-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, token in enumerate(args) if token.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    name_path = candidate / "name"
    name_path.write_text(name + "\n")
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    data = json.loads(review.read_bytes())
    data["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(data, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    items = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for p in (launcher, name_path, review, overlay):
        items[p.relative_to(candidate).as_posix()] = digest(p)
    manifest.write_text("".join(f"{items[key]}  {key}\n" for key in sorted(items)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                   cwd=candidate, check=True)
    return {
        "scope": "Diagnostic only. One event trio per sixteen eligible calls, by DP leader, prefix and reuse.",
        "control_launch_sha256": binding["reference_launch_sha256"],
        "launch_sha256": digest(launcher), "source_sha256": REFERENCE,
        "instrumented_sha256": digest(overlay), "inputs_sha256": digest(manifest),
        "frozen_inputs": binding["frozen_input_files"], "compile_seed_files": binding["compile_seed_files"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.control.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
