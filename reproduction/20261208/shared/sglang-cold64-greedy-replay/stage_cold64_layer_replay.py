"""Stage layer sampling on the validated target-only cold-64K deployment."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from dp_sync_shm import SharedExchange


PINS = {
    "inputs.sha256": "3cba0ff1fc0794d415271a723bf574e845f06c87e23a504ac600bd0d51dce796",
    "launch.sh": "c541447b0427db2807757adab41feb86ade131890cb03baaacc8f8059cba7ac2",
    "fixed-answer-65536.json": "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057",
    "run_sglang_a3_tail_formal.sh": "fba3d7b1430c506615578ed4d6322ceab0c0e59f47a935b8fc7e460a5135d40e",
}
MODEL = "446a7bde07f90ae27690c023ff83d3d1cfe897b73fb7a2d463dcbb6b9eb38c63"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
DESTINATION = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
OBSERVER = "layer_replay_observer.py"
WORKLOAD = "run_layer_replay_workload.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind(path):
    assert digest(path) == MODEL
    text = path.read_text()
    tree = ast.parse(text)
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Model")
    method, = (node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name == "_forward_layers_hc_pre_from_prev")
    lines = text.splitlines(keepends=True)
    begin, end = method.lineno - 1, method.end_lineno
    for node in sorted((n for n in ast.walk(method) if isinstance(n, ast.Return)),
                       key=lambda n: -n.lineno):
        pad = " " * node.col_offset
        lines.insert(node.lineno - 1, pad + "if layer_probe is not None:\n" +
                     pad + "    layer_probe.state('return', self.end_layer, state)\n" +
                     pad + "    layer_probe.finish()\n")
        end += 1
    block = "".join(lines[begin:end])
    start = "        state = mhc.HcState(hidden_states)\n"
    loop = "        for i in range(self.start_layer, self.end_layer):\n"
    assert block.count(start) == block.count(loop) == 1
    block = block.replace(start, start + """        from layer_replay_observer import Observer
        layer_probe = None
        if not get_is_capture_mode() and not is_in_breakable_cuda_graph():
            layer_probe = Observer.begin(forward_batch)
        if layer_probe is not None:
            layer_probe.tensor('entry', -1, 'embedding', hidden_states)
""", 1)
    block = block.replace(loop, loop + """            if layer_probe is not None:
                layer_probe.state('layer_input', i, state)
""", 1)
    result = "".join(lines[:begin]) + block + "".join(lines[end:])
    compile(result, path.name, "exec")
    return result


def seed(reference, candidate, args):
    count = 0
    prefixes = ("TRITON_CACHE_DIR=", "TORCH_EXTENSIONS_DIR=")
    paths = [Path(a.split("=", 1)[1]) for a in args if a.startswith(prefixes)]
    for cache in paths:
        relative = Path("runtime") / cache.relative_to("/task")
        old, new = reference / relative, candidate / relative
        for path in old.rglob("*"):
            if path.is_symlink():
                raise ValueError("Unexpected symlink in the compiler cache")
            if not path.is_file() or path.name == "lock" or path.suffix in (".lock", ".tmp"):
                continue
            destination = new / path.relative_to(old)
            if not destination.exists():
                destination.parent.mkdir(exist_ok=True, parents=True)
                copy2(path, destination)
                count += 1
    return count


def stage(reference, candidate):
    assert not any(candidate.iterdir())
    assert (reference / "formal.exit").read_text().strip() == "0"
    assert all(digest(reference / k) == v for k, v in PINS.items())
    entries = {}
    for line in (reference / "inputs.sha256").read_text().splitlines():
        wanted, name = line.split(maxsplit=1)
        path = reference / name
        path.resolve(strict=True).relative_to(reference)
        assert not path.is_symlink() and digest(path) == wanted
        (candidate / name).parent.mkdir(exist_ok=True, parents=True)
        copy2(path, candidate / name)
        entries[name] = wanted
    original = shlex.split((reference / "launch.sh").read_text())
    args = original.copy()
    for i, value in enumerate(original[1:], 1):
        if original[i - 1] != "-v":
            continue
        host, dest, *mode = value.split(":")
        source = Path(host)
        if source.is_relative_to(reference):
            target = candidate / source.relative_to(reference)
            if source.is_dir():
                target.mkdir(exist_ok=True, parents=True)
            target.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(target), dest, *mode))
    pin, = (token.split(":")[0] for token in args if token.endswith(f":{DESTINATION}:ro"))
    model = Path(pin)
    model.write_text(bind(model))
    seeds = seed(reference, candidate, args)

    shared = candidate / "runtime/dp-sync-shm"
    state = shared / "exchange.bin"
    assert not state.exists() and state.relative_to(candidate).as_posix() not in entries
    exchange = SharedExchange(shared / "libdp_sync_shm.so", state, 16, 13, create=True)
    exchange.close()
    probe = candidate / "runtime/greedy-replay"
    for name in (OBSERVER, WORKLOAD):
        copy2(Path(__file__).with_name(name), probe / name)
    assert not (probe / "samples.jsonl").exists()
    (candidate / "runtime/baseline/sglang").mkdir(exist_ok=True, parents=True)
    name = f"task18-sglang-cold64-layer-replay-{candidate.name.rsplit('.',1)[-1]}"
    args[args.index("--name") + 1] = name
    label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
    args[label] = "task18.run=" + name
    idx = args.index(IMAGE)
    args[idx:idx] = ["-v", f"{probe / OBSERVER}:/sgl-workspace/sglang/python/{OBSERVER}:ro"]
    assert args[-1] == original[-1]
    (candidate / "name").write_text(name + "\n")
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    notes = json.loads(review.read_bytes())
    notes["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(notes, indent=2) + "\n")

    script = candidate / "run_sglang_a3_tail_formal.sh"
    text = script.read_text()
    old = "/task/greedy-replay/probe_cold64_greedy_replay.py"
    assert text.count(old) == 1
    script.write_text(text.replace(old, "/task/greedy-replay/" + WORKLOAD))
    for p in (candidate / "name", launcher, review, model, probe / OBSERVER, probe / WORKLOAD, script):
        entries[p.relative_to(candidate).as_posix()] = digest(p)
    (candidate / "inputs.sha256").write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=candidate, check=True)
    subprocess.run(["bash", "-n", script], check=True)
    return {"original_model_sha256": MODEL, "model_overlay_sha256": digest(model),
            "candidate_launch_sha256": digest(launcher), "observer_sha256": digest(probe / OBSERVER),
            "existing_compiler_seeds": seeds,
            "scope": "Cold single-request layer snapshots. Same target-only backend, fixture and serving config."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    a = parser.parse_args()
    print(json.dumps(stage(a.reference.resolve(strict=True), a.candidate.resolve(strict=True)), indent=2))
