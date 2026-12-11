"""Enable per-request SGLang draft counters in the pinned AISBench client."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess

from stage_graph_query_readback import stage as clone_formal
from stage_fuseep_batch_validation_formal import read_manifest


CLIENT_SHA256 = "8170e1ca344340a4919e05fb61df7bfdcd8d7f7b7cca9d427924d793c89da086"
RUNNER_SHA256 = "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933"
CLIENT_DESTINATION = "/benchmark/ais_bench/benchmark/models/api_models/vllm_custom_api.py"
COUNTERS = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")


def bind_client(source):
    if sha256(source).hexdigest() != CLIENT_SHA256:
        raise ValueError("Unexpected AISBench client implementation")
    text = source.decode()
    model, = (n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "VLLMCustomAPI")
    edits = {
        "get_request_body": (
            "        return request_body\n",
            '        request_body["return_spec_tokens_details"] = True\n',
        ),
        "parse_stream_response": (
            "        generated_text = \"\"\n",
            f"""        details = (api_response.get("sglext") or {{}}).get("spec_tokens_details")
        if details is not None:
            counters = {{key: details[key] for key in {COUNTERS!r}}}
            if not all(type(v) is int and v >= 0 for v in counters.values()):
                raise ValueError("Invalid SGLang speculative counters")
            previous = output.extra_details_data.get("sglang_spec_tokens")
            if previous is not None and previous != counters:
                raise ValueError("Conflicting SGLang final speculative counters")
            output.extra_details_data["sglang_spec_tokens"] = counters
""",
        ),
    }
    lines = text.splitlines(keepends=True)
    for method in reversed(model.body):
        if isinstance(method, ast.AsyncFunctionDef) and method.name in edits:
            a,b = method.lineno - 1,method.end_lineno
            body = "".join(lines[a:b])
            anchor,added = edits.pop(method.name)
            assert body.count(anchor) == 1
            lines[a:b] = body.replace(anchor, added + anchor, 1).splitlines(keepends=True)
    assert not edits
    patched = "".join(lines)
    compile(patched, CLIENT_DESTINATION, "exec")
    return patched


def configure(control, candidate, accepted_hash, launch_hash, inputs_hash, client_source, *, combined_fp32=False):
    if combined_fp32:
        from prepare_cold64_draft_wob_aicpu import DRAFT_DESTINATION, DRAFT_MODEL_PIN, bind_draft_wob_wire_fp32
        from stage_cold64_row_scatter_formal import stage

        proof = stage(control, candidate, accepted_hash, launch_hash, inputs_hash,
                      row_scatter=False, scoped_all_reduce=True, target_verify_fp32=True)
        argv = shlex.split((candidate / "launch.sh").read_text())
        paths = {Path(arg.split(":", 1)[0]) for i, arg in enumerate(argv)
                 if i and argv[i-1] == "-v" and arg.endswith(f":{DRAFT_DESTINATION}:ro")}
        draft, = paths
        draft.resolve(strict=True).relative_to(candidate)
        assert not draft.is_symlink() and sha256(draft.read_bytes()).hexdigest() == DRAFT_MODEL_PIN
        draft.write_text(bind_draft_wob_wire_fp32(draft.read_text(), layers=(0, 1, 2)))
        draft_name = draft.relative_to(candidate).as_posix()
        proof["changed_files"][draft_name] = sha256(draft.read_bytes()).hexdigest()
        model_changes = {draft_name:proof["changed_files"][draft_name]}
    else:
        proof = clone_formal(control, candidate, accepted_hash, launch_hash, inputs_hash,
                             build_backend=None, run_label="spec-counters")
        model_changes = {}
    runner = candidate / "runtime/run_benchmark.py"
    raw = runner.read_bytes()
    assert sha256(raw).hexdigest() == RUNNER_SHA256
    client = candidate / "runtime/task18_vllm_custom_api.py"
    client.write_text(bind_client(client_source.read_bytes()))
    text = raw.decode()
    mount = "'-v',str(model)+':/task/tokenizer:ro',"
    assert text.count(mount) == 1
    binding = f"'-v',str(runtime/'{client.name}')+':{CLIENT_DESTINATION}:ro',"
    text = text.replace(mount, mount + binding)
    compile(text, str(runner), "exec")
    runner.write_text(text)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    changed = {p.relative_to(candidate).as_posix():sha256(p.read_bytes()).hexdigest() for p in (client,runner)}
    entries.update(model_changes)
    entries.update(changed)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["sha256sum","--check","--strict","--quiet",manifest.name],cwd=candidate,check=True)
    return {**proof,"scope":"Cold C16 diagnostic with per-request speculative counters", "client_changes":changed,
            "request_extension":"return_spec_tokens_details", "formal_scoring":False,
            "combined_fp32":combined_fp32}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("accepted_hash")
    parser.add_argument("launch_hash")
    parser.add_argument("inputs_hash")
    args = parser.parse_args()
    vendor_client=Path(__file__).with_name("vllm_custom_api.stock.py")
    mode = os.environ.get("TASK18_SPEC_DIAGNOSTIC_MODE", "control")
    if mode not in {"control", "fp32-draft-and-verify"}:
        parser.error("Unknown speculative counter diagnostic mode")
    print(json.dumps(configure(args.control,args.candidate,args.accepted_hash,args.launch_hash,args.inputs_hash,vendor_client,
                               combined_fp32=mode=="fp32-draft-and-verify"),indent=2))
