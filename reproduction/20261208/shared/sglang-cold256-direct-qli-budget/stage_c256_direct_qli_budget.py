"""Clone the selected cold-256K arm and bind mode-3 event markers only."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold128_dynamic_tokenizer import FLAG, stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


SOURCE = "a9d10fa74597c99cc48ea4491af5d3d3307cad09b49d4e960cc30d33b6dc9940"
PACKAGE = Path("runtime/combined_qli")
WRAPPER = PACKAGE / "qli_local_preparation.py"
HELPER = "qli_mode3_stage_events.py"
ENVIRONMENT = "SGLANG_TASK18_MODE3_BUDGET_DIR=/task/qli-mode3-budget"


def insert_before(text, anchor, code):
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected mode-3 source anchor: {anchor!r}")
    return text.replace(anchor, code + anchor, 1)


def emit(source):
    assert digest(source) == SOURCE
    text = insert_before(source.read_text(), "from qli_query_rows import call_local_qli\n",
                         "from qli_mode3_stage_events import begin_mode3_sample\n")
    text = insert_before(text, "    q,scale=quantize_query(query[rows])\n",
                         "    sample = begin_mode3_sample(partition, mode, lengths_output is not None)\n")
    for idx, anchor in enumerate((
        '    virtual_pages = getattr(partition, "virtual_pages", None)\n',
        "    finalized = finalize_indices(local.squeeze(1), positions[rows], plan.ratio)\n",
        "    gather_into(full,finalized)\n",
        "    if lengths_output is not None:\n",
    ), 1):
        text = insert_before(text, anchor, f"    if sample is not None:\n        sample.mark({idx})\n")
    text = insert_before(text, "    whole_candidates=None\n",
                         "    if sample is not None:\n        sample.finish()\n")
    compile(text, str(source), "exec")
    return text


def prepare(control, candidate, helper):
    binding = stage(control, candidate, 262144)
    local_preparation = candidate / WRAPPER
    local_preparation.write_text(emit(local_preparation))
    copied_helper = candidate / PACKAGE / HELPER
    copyfile(helper, copied_helper)
    (candidate / "runtime/qli-mode3-budget").mkdir()

    launcher = candidate / "launch.sh"
    argv = shlex.split(launcher.read_text())
    old = shlex.split((control / "launch.sh").read_text())[-1]
    assert argv[-1] == f"{old} {FLAG}"
    argv[-1] = old
    image, = (i for i, part in enumerate(argv) if part.startswith("sha256:") and len(part) == 71)
    argv[image:image] = ["-e", ENVIRONMENT]
    name = "task18-sglang-cold256-mode3-" + candidate.name.rsplit(".", 1)[-1]
    name_path = candidate / "name"
    name_path.write_text(name + "\n")
    argv[argv.index("--name") + 1] = name
    label, = (i for i, arg in enumerate(argv) if arg.startswith("task18.run="))
    argv[label] = "task18.run=" + name
    launcher.write_text(shlex.join(argv) + "\n")
    review = candidate / "launch-review.json"
    doc = json.loads(review.read_bytes())
    doc["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(doc, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for p in (launcher, name_path, review, local_preparation, copied_helper):
        entries[p.relative_to(candidate).as_posix()] = digest(p)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--strict", "--check", "--quiet", manifest.name],
                   check=True, cwd=candidate)
    return {
        "scope": "Passive mode-3 sample. No added NPU synchronize or model serving option.",
        "scored_control_launch_sha256": binding["reference_launch_sha256"],
        "launch_sha256": digest(launcher), "inputs_sha256": digest(manifest),
        "reference_source_sha256": SOURCE, "instrumented_source_sha256": digest(local_preparation),
        "helper_sha256": digest(copied_helper), "sampling_stride": 32,
        "frozen_input_files": binding["frozen_input_files"], "compile_seed_files": binding["compile_seed_files"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "helper"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
