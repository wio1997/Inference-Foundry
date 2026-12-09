"""Resume independent full-model trials after the kernel probe has released its devices."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

from resume_w8_prefill_probe_queue import atomic_text, await_terminal, launch, move_failed

OLD_GATE = '[[ $(cat "$preceding/probe.exit") == 0 ]] || exit 77'
RELEASE_GATE = '[[ $(cat "$preceding/probe.exit") =~ ^[0-9]+$ ]] || exit 77'


def prepare_burst_launcher(retry, original):
    source = original.read_text()
    if source.count(OLD_GATE) != 1 or RELEASE_GATE in source:
        raise ValueError("Unexpected original predecessor check")
    replacement = retry / "run_cold256_burst_yield_pair_release_gate.sh"
    with replacement.open("x") as handle:
        handle.write(source.replace(OLD_GATE, RELEASE_GATE, 1))
    subprocess.run(["bash", "-n", str(replacement)], check=True)
    return replacement


def continue_trials(retry):
    root = retry.parent
    specs = json.loads((retry / "original-queue.json").read_bytes())
    generation = json.loads((retry / "recovered-queue.json").read_bytes())
    audit = json.loads((retry / "device-summary.json").read_bytes())
    if (audit["probe_exit"] != 124 or
        [(shape["rows_per_rank"], shape["ranks"], shape["expert_counts_exact"])
         for shape in audit["shapes"]] != [(512, 16, True), (2048, 16, True)]):
        raise ValueError("The timeout recovery requires the full audited device receipt")
    if await_terminal(retry, "probe.exit", generation["device_probe"]) != 124:
        raise ValueError("The original timeout and released process were not confirmed")
    previous_name = f"task18-deepinfer-w8-route-{retry.name.rsplit('.', 1)[1]}"
    occupied = subprocess.check_output(["docker", "ps", "--filter", f"label=task18.run={previous_name}",
                                        "--format", "{{.Names}}"], text=True, timeout=15)
    if occupied.strip():
        raise RuntimeError("The probe container is still running")

    previous = retry / "after-probe-timeout"
    groups = ("burst_pair", "prefix_pair")
    for group in groups:
        stage = Path(specs[group]["stage"])
        if await_terminal(stage, "pair.exit", generation[group]) != 77:
            raise RuntimeError(f"{group} did not terminate on its independent predecessor")
        if any(stage.glob("*/active-run.path")):
            raise RuntimeError(f"{group} has already submitted an arm")
    review = specs["burst_audit"]
    review_stage = Path(review["stage"])
    if await_terminal(review_stage, "accounting.exit", generation["burst_audit"]) == 0:
        raise RuntimeError("Cannot rerun a successful evaluator")

    previous.mkdir()
    burst_argv = specs["burst_pair"]["argv"].copy()
    burst_argv[1] = str(prepare_burst_launcher(retry, root / burst_argv[1]))
    burst_argv[5] = str(retry)
    renewed = {}
    for group, argv in zip(groups, (burst_argv, specs["prefix_pair"]["argv"])):
        stage = Path(specs[group]["stage"])
        with (stage / "pair.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            move_failed(stage, group, ("pair.exit", "pair.pid", "pair.phase",
                                      "recovery-controller.log"), previous)
        renewed[group] = launch(argv, root, stage / "released-controller.log", stage / "pair.pid")

    move_failed(review_stage, "burst_audit", ("accounting.exit", "accounting.pid", "accounting.log",
                                            "cold256-burst-evaluation.json.next"), previous)
    result = review_stage / "cold256-burst-evaluation.json"
    command = [
        "/bin/bash", "-c",
        '"$@" >"$0.next"; rc=$?; if [[ "$rc" == 0 ]]; then mv -f -- "$0.next" "$0"; fi; '
        'printf "%s\\n" "$rc" >"$(dirname -- "$0")/accounting.exit.next"; '
        'mv -f -- "$(dirname -- "$0")/accounting.exit.next" "$(dirname -- "$0")/accounting.exit"; exit "$rc"',
        str(result), "nice", "-n", "15", "ionice", "-c", "3", *review["argv"]
    ]
    renewed["burst_audit"] = launch(command, root, review_stage / "accounting.log",
                                    review_stage / "accounting.pid")
    atomic_text(retry / "continued-queue.json", json.dumps(renewed, indent=2) + "\n")
    return renewed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retry", type=Path)
    retry = parser.parse_args().retry.resolve(strict=True)
    with (retry / "continue.lock").open("ab") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(continue_trials(retry), indent=2), flush=True)
