"""Add terminal Verify observations to an isolated copy of the selected 64K launch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace

from prepare_cold64_tail_tokenizer import FLAG, stage


SOURCE = "edb5490cc635cad957df411b9d663152048ad180d054f707fd68d1c372babdfa"
TARGET = "/sgl-workspace/sglang/python/sglang/srt/managers/tokenizer_manager.py"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
META_KEYS = (
    "id", "prompt_tokens", "num_retractions", "request_received_ts",
    "api_server_dispatch_finish_ts", "request_finished_ts", "first_token_latency",
    "forward_entry_time", "prefill_finished_time", "queue_time", "decode_throughput",
    "spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts",
    "spec_correct_drafts_histogram",
)
HOOK = '''

def _task18_log_finished_verify(state, meta_info, completion_tokens):
    if meta_info.get("prompt_tokens") != 65536 or completion_tokens != 1024:
        return
    prompt = getattr(state.obj, "text", None)
    if not isinstance(prompt, str):
        return
    from hashlib import sha256

    fields = {name: meta_info.get(name) for name in __META_KEYS__}
    fields["completion_tokens"] = completion_tokens
    fields["input_sha256"] = sha256(prompt.encode()).hexdigest()
    logger.info("TASK18_FINISHED_VERIFY %s", json.dumps(fields, separators=(",", ":")))
'''.replace("__META_KEYS__", repr(META_KEYS))
INSERT = "                del self.rid_to_state[rid]\n"
LOGGER = "logger = logging.getLogger(__name__)\n"
CALL = '''                if isinstance(recv_obj, (BatchStrOutput, BatchTokenIDOutput)):
                    _task18_log_finished_verify(state, meta_info, recv_obj.completion_tokens[i])

'''


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_fixture():
    rows = []
    namespace = {
        "json": json,
        "logger": SimpleNamespace(info=lambda marker, value: rows.append((marker, json.loads(value)))),
    }
    exec(compile(HOOK, "<native-verify-hook>", "exec"), namespace)
    observe = namespace["_task18_log_finished_verify"]
    state = SimpleNamespace(obj=SimpleNamespace(text="frozen input"))
    meta = {"id": "request", "prompt_tokens": 65536, "spec_verify_ct": 300,
            "spec_num_proposed_drafts": 1200, "spec_num_correct_drafts": 724,
            "private": "excluded"}
    observe(state, meta, 1024)
    observe(state, meta, 3)
    observe(state, dict(meta, prompt_tokens=32768), 1024)
    observe(SimpleNamespace(obj=SimpleNamespace(text=None)), meta, 1024)
    assert len(rows) == 1
    marker, row = rows[0]
    assert marker == "TASK18_FINISHED_VERIFY %s"
    assert row["input_sha256"] == sha256(b"frozen input").hexdigest()
    assert row["completion_tokens"] == 1024 and row["spec_verify_ct"] == 300
    assert "private" not in row and "text" not in row


def prepare(control, candidate, tokenizer_source, arm):
    assert digest(tokenizer_source) == SOURCE
    verify_fixture()
    source = tokenizer_source.read_text()
    assert source.count(LOGGER) == 1
    # Match the terminal generation path rather than other RID cleanup sites.
    anchor = "\n" + INSERT + "\n                self._release_lora_once(state)"
    assert source.count(anchor) == 1
    emitted = source.replace(LOGGER, LOGGER + HOOK).replace(
        anchor, "\n" + CALL + INSERT + "\n                self._release_lora_once(state)"
    )
    compile(emitted, TARGET, "exec")
    proof = stage(control, candidate, 65536)
    overlay = candidate / "verify-observer"
    overlay.mkdir()
    patched = overlay / "tokenizer_manager.py"
    patched.write_text(emitted)

    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    original = shlex.split((control / "launch.sh").read_text())[-1]
    assert args[-1] == f"{original} {FLAG}"
    assert "--enable-metrics" not in shlex.split(original)
    args[-1] = original + (f" {FLAG}" if arm == "dynamic" else "") + " --enable-metrics"
    assert not any(TARGET in token for token in args)
    index = args.index(IMAGE)
    args[index:index] = ["-v", f"{patched}:{TARGET}:ro"]
    name = f"task18-sglang-cold64-verify-{arm}-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, token in enumerate(args) if token.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    (candidate / "name").write_text(name + "\n")
    launcher.write_text(shlex.join(args) + "\n")
    launch_hash = digest(launcher)
    review = candidate / "launch-review.json"
    record = json.loads(review.read_bytes())
    record["formal_launch_sha256"] = launch_hash
    review.write_text(json.dumps(record, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    for path in (candidate / "name", launcher, review, patched):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                   cwd=candidate, check=True)
    return {
        "scope": "Diagnostic only. Native metrics and one terminal log per completed request.",
        "arm": arm, "reference_launch_sha256": proof["reference_launch_sha256"],
        "launch_sha256": launch_hash, "tokenizer_source_sha256": SOURCE,
        "observer_sha256": digest(patched), "inputs_sha256": digest(manifest),
        "frozen_input_files": proof["frozen_input_files"],
        "compile_seed_files": proof["compile_seed_files"], "terminal_field_fixture": "passed",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "tokenizer_source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=("control", "dynamic"))
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
