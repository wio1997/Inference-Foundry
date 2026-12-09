"""Mark one frozen OpenAI completion prompt in an isolated diagnostic launch."""

import argparse
import ast
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
from types import SimpleNamespace

COMPLETION_SHA = "0466af3209d6cc68f6b0afdb87515dbc4e5262274ab36752e9ff2b1b5f56c3aa"
DEST = "/sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/serving_completions.py"
ANCHOR = "            rid=request.rid,\n"
CLASS = "class OpenAIServingCompletion(OpenAIServingBase):\n"
HELPER = '''def _task18_trace_rid(request):
    if request.rid is not None or not isinstance(request.prompt, str):
        return request.rid
    import hashlib
    import json
    import os

    prompt_hash = os.environ.get("SGLANG_TASK18_TRACE_PROMPT_SHA256")
    if prompt_hash:
        serialized = json.dumps(request.prompt, ensure_ascii=False, sort_keys=True).encode()
        if hashlib.sha256(serialized).hexdigest() == prompt_hash:
            return os.environ["SGLANG_REQUEST_TRACE_RID"]
    return request.rid


'''


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check_prompts(accepted, target):
    if digest(accepted) != target["measurement_receipt_sha256"]:
        raise ValueError("The replay does not bind the selected formal input")
    scope = {}
    exec(compile(HELPER, "<trace-rid-helper>", "exec"), scope)
    mark = scope["_task18_trace_rid"]
    os.environ["SGLANG_TASK18_TRACE_PROMPT_SHA256"] = target["input_sha256"]
    os.environ["SGLANG_REQUEST_TRACE_RID"] = target["target_request_id"]
    counts = {}
    for phase in json.loads(accepted.read_bytes())["phase_checks"]:
        if phase["input_tokens"] != 32768:
            continue
        data = (accepted.parent / phase["details"]).read_bytes()
        if sha256(data).hexdigest() != phase["details_sha256"]:
            raise ValueError("The retained input payload differs")
        prompts = [json.loads(r)["input"] for r in data.splitlines() if r.strip()]
        observed = [mark(SimpleNamespace(prompt=p, rid=None)) for p in prompts]
        matches = [position for position, rid in enumerate(observed) if rid == target["target_request_id"]]
        if any(mark(SimpleNamespace(prompt=p, rid="client-provided")) != "client-provided" for p in prompts):
            raise ValueError("An explicit client RID changed")
        counts[phase["phase"]] = {"requests": len(prompts), "matches": len(matches), "positions": matches}
    if counts["warmup"]["requests"] != 16 or counts["warmup"]["matches"] != 0:
        raise ValueError("The selected observer could run during warmup")
    if counts["formal"]["requests"] != 32 or counts["formal"]["matches"] != 1:
        raise ValueError("The formal replay must contain the tracked prompt exactly once")
    return counts


def bind(stage, source, accepted, target_path):
    with (stage / "formal.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (stage / "formal.phase").exists() or (stage / "formal.exit").exists():
            raise ValueError("The diagnostic service has started")
        if digest(source) != COMPLETION_SHA:
            raise ValueError("The OpenAI completion source changed")
        text = source.read_text()
        if text.count(ANCHOR) != 1 or text.count(CLASS) != 1:
            raise ValueError("The completion routing code changed")
        tree = ast.parse(text)
        complete, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OpenAIServingCompletion")
        convert, = (node for node in complete.body if isinstance(node, ast.FunctionDef) and node.name == "_convert_to_internal_request")
        anchor_line = text[:text.index(ANCHOR)].count("\n") + 1
        if not convert.lineno < anchor_line < convert.end_lineno:
            raise ValueError("The RID anchor is outside the completion conversion method")
        target = json.loads(target_path.read_bytes())
        matches = check_prompts(accepted, target)
        patched = text.replace(CLASS, HELPER + CLASS).replace(ANCHOR, "            rid=_task18_trace_rid(request),\n")
        overlay = stage / "trace-overlay/serving_completions.py"
        compile(patched, str(overlay), "exec")
        launch = stage / "launch.sh"
        args = shlex.split(launch.read_text())
        rid = target["target_request_id"]
        if args.count(f"SGLANG_REQUEST_TRACE_RID={rid}") != 1 or any(DEST in arg for arg in args):
            raise ValueError("The expected scheduler observer is absent or the completion overlay already exists")
        image = args.index("sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517")
        args[image:image] = ["-v", f"{overlay}:{DEST}:ro", "-e", f"SGLANG_TASK18_TRACE_PROMPT_SHA256={target['input_sha256']}"]
        updated = shlex.join(args) + "\n"
        updated_sha = sha256(updated.encode()).hexdigest()
        report = stage / "launch-review.json"
        review = json.loads(report.read_bytes())
        review["formal_launch_sha256"] = updated_sha
        review_text = json.dumps(review, indent=2) + "\n"
        manifest = stage / "inputs.sha256"
        replacements = {"launch.sh": updated.encode(), "launch-review.json": review_text.encode()}
        entries = []
        for line in manifest.read_text().splitlines():
            old, name = line.split(maxsplit=1)
            current = sha256(replacements[name]).hexdigest() if name in replacements else old
            entries.append(f"{current}  {name}")
        overlay_sha = sha256(patched.encode()).hexdigest()
        entries.append(f"{overlay_sha}  {overlay.relative_to(stage)}")
        overlay.write_text(patched)
        launch.write_text(updated)
        report.write_text(review_text)
        manifest.write_text("\n".join(entries) + "\n")
    return {"scope": "Offline RID mapping fixture and private launch binding. Runtime trace collection is pending.",
            "completion_source_sha256": COMPLETION_SHA, "trace_completion_sha256": overlay_sha,
            "trace_launch_sha256": updated_sha, "target_request_id": rid, "replay_matches": matches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "source", "accepted", "target_path"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(bind(*(path.resolve(strict=True) for path in vars(args).values())), indent=2))
