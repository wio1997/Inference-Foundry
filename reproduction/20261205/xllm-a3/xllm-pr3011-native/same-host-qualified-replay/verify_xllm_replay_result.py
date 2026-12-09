"""Verify that a relocated xLLM run uses the donor flags and scores cold I/O."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex


def rank_fingerprints(run):
    by_rank = {}
    for rank in range(16):
        argv = shlex.split((run / f"rank-{rank}.argv").read_text())
        executable = str(run.parent / "reference-images/xllm-a3-pr3011/package/xllm/xllm")
        if argv.count(executable) != 1:
            raise ValueError(f"Unexpected engine command on rank {rank}")
        engine_index = argv.index(executable)
        command = [*argv[:engine_index], "<xllm>"]
        names = set()
        for arg in argv[engine_index + 1:]:
            flag, separator, value = arg.partition("=")
            if flag in {"--model", "--draft_model"}:
                if not separator or value != str(run / "model-context") or flag in names:
                    raise ValueError(f"Unexpected model mount for {flag} on rank {rank}")
                names.add(flag)
                arg = f"{flag}=<model-context>"
            command.append(arg)
        if names != {"--model", "--draft_model"}:
            raise ValueError(f"Missing target or draft model on rank {rank}")
        payload = json.dumps(command, separators=(",", ":")).encode()
        by_rank[str(rank)] = sha256(payload).hexdigest()
    return by_rank


def check_window(run, phase, profile, count):
    raw = (run / "aisbench" / f"{phase}_{profile}_validated.json").read_bytes()
    score = json.loads(raw)
    request = score["request"]
    if (not score["steady_activity_passed"]
            or not score["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
            or not request["exact_actual_inputs_match_shared_dataset"]
            or (request["input_tokens"], request["successful"], request["output_tokens"],
                request["max_concurrency"]) != (profile, count, 1024, 16)):
        raise ValueError(f"{phase} did not meet the {profile} scoring contract")
    return {"evidence_sha256": sha256(raw).hexdigest(), "timing": score["timing"]}


def verify(source, run, profile):
    expected = json.loads((source / "rank-command-sha256.json").read_text())
    if expected != rank_fingerprints(run):
        raise ValueError("One or more rank commands differ from the donor")
    quality = (run / f"fixed-answer-{profile}.json").read_bytes()
    if quality != (source / "fixed-answer.json").read_bytes():
        raise ValueError("Fixed answers differ from the selected configuration")
    return {"input_tokens": profile, "rank_count": len(expected),
            "fixed_answer_sha256": sha256(quality).hexdigest(),
            "warmup": check_window(run, "warmup", profile, 16),
            "formal": check_window(run, "formal", profile, 32)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("profile", type=int, nargs="?")
    args = parser.parse_args()
    if args.run is None:
        result = rank_fingerprints(args.source.resolve(strict=True))
    else:
        result = verify(args.source, args.run.resolve(strict=True), args.profile)
    print(json.dumps(result, indent=2))
