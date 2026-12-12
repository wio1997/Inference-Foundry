"""Stage ordered tokenization over the qualified cold 256K two-wave arm."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from stage_c256_prefill_two_waves import QUALITY, stage
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED, TWO_WAVE_WRAPPER, normalized_args
from stage_fuseep_batch_validation_formal import digest, read_manifest


STANDBY_ACCEPTED = "d5bda63751332ede37b1658870e25020b1c95f1a296b73c19a0032f5b48ed29d"
TOKENIZER_MANAGER = "/sgl-workspace/sglang/python/sglang/srt/managers/tokenizer_manager.py"
MANAGER_SHA = "edb5490cc635cad957df411b9d663152048ad180d054f707fd68d1c372babdfa"
SUPPORT = "task18_ordered_tokenizer.py"
OPTION = "SGLANG_TASK18_ORDERED_TOKENIZER"
ANCHOR = "            self.async_dynamic_batch_tokenizer = None\n"
SETUP = """
        if os.environ.get("SGLANG_TASK18_ORDERED_TOKENIZER") == "1":
            from task18_ordered_tokenizer import OrderedTokenizerWorkers

            if (self.async_dynamic_batch_tokenizer is not None or self.processor is not None
                    or type(self.tokenizer).__name__ != "TokenizersBackend"):
                raise ValueError("Ordered tokenization requires the standalone text TokenizersBackend")
            tokenizers = [
                get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )
                for _ in range(4)
            ]
            self.async_dynamic_batch_tokenizer = OrderedTokenizerWorkers(tokenizers)
"""


def render_manager(source):
    assert digest(source) == MANAGER_SHA
    text = source.read_text()
    assert text.count(ANCHOR) == 1 and OPTION not in text
    rendered = text.replace(ANCHOR, ANCHOR + SETUP)
    compile(rendered, TOKENIZER_MANAGER, "exec")
    return rendered


def prepare(reference, selected, candidate, source, cpu_evidence):
    proof = json.loads(cpu_evidence.read_bytes())
    assert (proof["input_tokens"], proof["matched_token_id_fingerprints"]) == (262144, 16)
    assert proof["tokenizer_type"] == "TokenizersBackend"
    times = proof["median_seconds"]
    assert times["independent_4"]["first_four_s"] < times["serial"]["first_four_s"]
    accepted, = (selected / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) in (TWO_WAVE_ACCEPTED, STANDBY_ACCEPTED)
    assert (selected / "formal.exit").read_text().strip() == "0"
    assert digest(selected / "fixed-answer-262144.json") == QUALITY
    info = stage(reference, candidate, "two-wave")
    assert info["wrapper_sha256"] == TWO_WAVE_WRAPPER
    assert normalized_args(candidate) == normalized_args(selected)
    overlay = candidate / "overlay"
    manager = overlay / "task18_ordered_tokenizer_manager.py"
    manager.write_text(render_manager(source))
    helper = overlay / SUPPORT
    copy2(Path(__file__).with_name(SUPPORT), helper)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    assert not any(TOKENIZER_MANAGER in arg or OPTION in arg for arg in args)
    assert "--enable-dynamic-batch-tokenizer" not in shlex.split(args[-1])
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-e", f"{OPTION}=1", "-v", f"{manager}:{TOKENIZER_MANAGER}:ro",
                        "-v", f"{helper}:/sgl-workspace/sglang/python/{SUPPORT}:ro"]
    name = candidate / "name"
    previous = name.read_text().strip()
    replacement = f"task18-cold256-ordered-tokenizer-{candidate.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = replacement
    args[args.index(f"task18.run={previous}")] = f"task18.run={replacement}"
    launch.write_text(shlex.join(args) + "\n")
    name.write_text(replacement + "\n")
    compare = normalized_args(candidate)
    del compare[entry:entry + 6]
    assert compare == normalized_args(selected)
    review = candidate / "launch-review.json"
    metadata = json.loads(review.read_bytes())
    metadata["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    values = read_manifest(manifest)
    for path in (launch, name, review, manager, helper):
        values[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(values.items())))
    old = read_manifest(selected / "inputs.sha256")
    differences = {key for key in old.keys() | values.keys() if old.get(key) != values.get(key)}
    assert differences == {path.relative_to(candidate).as_posix()
                           for path in (launch, name, review, manager, helper)}
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**info, "selected_accepted_sha256": digest(accepted), "cpu_evidence_sha256": digest(cpu_evidence),
            "launch_sha256": digest(launch), "manager_sha256": digest(manager), "helper_sha256": digest(helper)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "selected", "candidate", "source", "cpu_evidence"):
        parser.add_argument(key, type=Path)
    paths = (value.resolve(strict=True) for value in vars(parser.parse_args()).values())
    print(json.dumps(prepare(*paths), indent=2))
