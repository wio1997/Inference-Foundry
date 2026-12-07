"""Stage the original and verified head-tiled DeepInfer packed Prefill arms."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil


EXPECTED = {
    "acquire_910c_node.sh": "c550b3ccd3f71a8f4f98c6fbc9f7010a5f4d4b66f53b57dfeeca53cc83322a50",
    "check_recent_ascend_containers.py": "8245dc520da64610e462fad0022f06f32d47c47093af6c5d905a213f31919586",
    "attention_backend.py": "ce46d7e7819fbf620716167adde5c9224e01277899d03f1f60dc880879d08d4b",
    "attention_prefill_packed.py": "d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51",
    "packed-source/deepinfer/hugging_face/loading.py": "294d7101bc6d563016096fd43a08670fa8dea475b2419132ad8c7bc71da9f5d0",
    "run_deepinfer_pr285_single.sh": "078322f06936fc19d0c9bdc6d457d2445e7ff26b5ce9bdfa1b531fba8518002e",
    "run_xllm_aisbench.py": "698032a13b1180b1ce112b4813941212bc13ef9058035d4d85232c7c6300f291",
}
HEAD_TILES_SHA = "85afbb00bd6459ae4b37a6661d4608ab1ad0832e99c40364a14a7df4ff0aa7c2"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected launcher preimage {old.strip()!r}")
    return text.replace(old, new)


def prepare(original, head_tiles, output):
    for name, expected in EXPECTED.items():
        if digest(original / name) != expected:
            raise ValueError(f"Unexpected packed runtime file {name}")
    if digest(head_tiles) != HEAD_TILES_SHA:
        raise ValueError("Expected the head-tiled device-tested source")
    server = replace_once(
        (original / "run_deepinfer_pr285_single.sh").read_text(),
        "    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n",
        '    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n'
        '    -e "DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=${DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE:-0}"\n',
    )
    runner = replace_once(
        (original / "run_xllm_aisbench.py").read_text(),
        "                max_attempts = 2 if scope.get('runtime_profile') == 'current' else 1",
        "                max_attempts = 2",
    )
    for arm, prefill in (("original", original / "attention_prefill_packed.py"), ("head-tiles", head_tiles)):
        stage = output / arm
        stage.mkdir()
        shutil.copyfile(original / "attention_backend.py", stage / "attention_backend.py")
        shutil.copyfile(prefill, stage / "attention_prefill_packed.py")
        for name in ("acquire_910c_node.sh", "check_recent_ascend_containers.py"):
            shutil.copyfile(original / name, stage / name)
        source = stage / "packed-source"
        shutil.copytree(original / "packed-source", source, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(stage / "attention_backend.py", source / "deepinfer/model_executor/layers/attention_backend.py")
        shutil.copyfile(prefill, source / "deepinfer/ascend_910c/ops/attention_prefill_packed.py")
        (stage / "run_deepinfer_pr285_single.sh").write_text(server)
        (stage / "run_xllm_aisbench.py").write_text(runner)
        (stage / "packed-overlay.sha256").write_text("".join(
            f"{digest(stage / name)}  {name}\n"
            for name in ("attention_backend.py", "attention_prefill_packed.py")
        ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("head_tiles", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.original, args.head_tiles, args.output)
