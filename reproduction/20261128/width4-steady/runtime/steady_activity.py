"""Keep compilation evidence separate from accepted AISBench windows."""
import json
from pathlib import Path
import re

COMPILE_LINE = re.compile(
    r"Starting torch\.compile|torch\.compile took|Graph capturing finished|"
    r"Recompiling|compilation cache miss|Triton compilation|"
    r"(?:opc|ccec).*(?:start|compile)|building (?:torch|extension|kernel)", re.I
)
CACHES = {
    "vllm": (
        "vllm_native134/cache/vllm/torch_compile_cache",
        "vllm_native134/cache/triton",
        "vllm_native134/cache/torch_extensions",
        "vllm_native134/ascend",
    ),
    "sglang": (
        "serve_g30/cache/inductor",
        "compat/probe_g5/home/.cache/torch_extensions/py312_cpu",
        "sglang_ascops53clamp/cache/triton",
        "sglang_penalty133/ascend",
    ),
}
TAIL_FILES = ("phase_boundaries.jsonl", "ownership.jsonl")


def list_cache_files(root, engine):
    files = {}
    for name in CACHES[engine]:
        for item in (root/name).rglob("*"):
            if item.is_file() and not item.is_symlink() and item.suffix != ".lock":
                stat = item.stat()
                files[str(item.relative_to(root))] = [stat.st_size,stat.st_mtime_ns]
    return files


def start_observation(runtime, engine, out):
    log = runtime/"baseline"/engine/"server.log"
    offsets = {name:(out/name).stat().st_size if (out/name).exists() else 0 for name in TAIL_FILES}
    return log,log.stat().st_size,list_cache_files(runtime,engine),offsets


def finish_observation(runtime, engine, before, proof_path):
    log,pos,previous,_ = before
    with log.open("rb") as f:
        assert log.stat().st_size>=pos
        f.seek(pos)
        lines=f.read().decode(errors="replace").splitlines()
    after=list_cache_files(runtime,engine)
    created=sorted(after.keys()-previous.keys())
    removed=sorted(previous.keys()-after.keys())
    modified=sorted(k for k in after.keys() & previous.keys() if after[k]!=previous[k])
    markers=[l for l in lines if COMPILE_LINE.search(l)]
    result={
        "sources":list(CACHES[engine]),
        "begin_log_byte":pos,
        "new_files":created,
        "removed_files":removed,
        "modified_files":modified,
        "compile_markers":markers,
        "observed_activity":bool(created or removed or modified or markers),
    }
    proof_path.write_text(json.dumps(result,indent=2)+"\n")
    return result


def retain_compile_affected_attempt(out, length, phase, attempt, offsets, score):
    name=f"{phase}_{length}"
    parent=out/"compile_flagged_attempts"/f"{name}_try{attempt}"
    parent.mkdir(parents=True)
    files=(name,f"{length}_{phase}_flush.txt",f"{length}_{phase}_command.json",
           f"{length}_{phase}_cli.log",f"{length}_{phase}_steady_activity.json")
    for key in files:
        (out/key).rename(parent/key)
    for key,offset in offsets.items():
        path=out/key
        with path.open("rb+") as file:
            file.seek(offset)
            remainder=file.read()
            assert remainder
            (parent/key).write_bytes(remainder)
            file.truncate(offset)
    (parent/"raw_validation.json").write_text(json.dumps(score,indent=2)+"\n")


def evidence_summary(proof):
    return {"compile_markers":len(proof["compile_markers"]),
            "created":len(proof["new_files"]),
            "removed":len(proof["removed_files"]),
            "modified":len(proof["modified_files"]),
            "observed_activity":proof["observed_activity"]}
