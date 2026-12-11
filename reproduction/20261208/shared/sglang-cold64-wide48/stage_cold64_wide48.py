"""Render the 48K Prefill experiment only on the pinned successful 64K combination."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

import stage_compact_formal_arm as compact
import wide48_attention as attn
from wide48_experts import expert_code


BASE_ACCEPTED = "0182767076e86e97b713d7c46f5764ae7d46306349b291e633cefedc599fbe25"
FEATURE = attn.FLAG_NAME + "=1"
NARROW = "--chunked-prefill-size 32768"
WIDE = "--chunked-prefill-size 49152"
READY_BASE_SHA256 = "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70"
FILE_PINS = {
    Path("swa-tail-overlay/deepseek_v4.py"):
        ("055ac8d66390ddf1d6de58678f84b1a0db5476605042d0ea518007eaf30ebc4a", attn.model_code),
    Path("overlay/a3_backend_candidate.py"):
        ("ccdb57de47fe3e7277439326a38a6506cd2836234c91f31392ae760fe95312e8", attn.backend_code),
    Path("runtime/continuation_G86_prefill_query_exchange_20261115/candidate/smla_query_parallel.py"):
        ("5b016e56182842dd168827fcab02563bdb4fe998f29ef134814d60297f72f31e", attn.exchange_code),
    Path("runtime/combined_qli/qli_query_parallel.py"):
        ("b2fc1bcb5a6f44c338f1e8e3ca36c3acd48c60692782eee6e678cd988991929e", attn.qli_code),
    Path("runtime/combined_qli/qli_local_preparation.py"):
        ("a9d10fa74597c99cc48ea4491af5d3d3307cad09b49d4e960cc30d33b6dc9940", attn.qli_preparation),
    Path("swa-tail-overlay/fuseep_dsv41.py"):
        ("30a95e29c3d88032bd683f98a5830d271b9ece171ad3d57ceb7d48e21c2c26de", expert_code),
}


def render(root):
    sources = {}
    for name, (pin, transform) in FILE_PINS.items():
        file = root / name
        if file.is_symlink() or not file.resolve(strict=True).is_relative_to(root) or compact.digest(file) != pin:
            raise ValueError(f"Unexpected selected source {name}")
        result = transform(file.read_text())
        compile(result, name.as_posix(), "exec")
        sources[name] = result
    return sources


def stage(root, reference):
    stage = root / "candidate"
    assert (reference / "formal.exit").read_text().strip() == "0"
    accepted, = reference.glob("runtime/results/sglang/*/accepted_phases.json")
    assert compact.digest(accepted) == BASE_ACCEPTED
    assert not any((stage / name).exists() for name in ("formal.phase", "formal.exit", "wide48-proof.json"))
    launch, review = stage / "launch.sh", stage / "launch-review.json"
    proof = json.loads((root / "compact-arm-proof.json").read_bytes())
    assert compact.digest(launch) == proof["candidate_launch_sha256"]
    ready = root / "readiness-recipe" / "check_ready.py"
    assert compact.digest(ready) == READY_BASE_SHA256
    text = ready.read_text()
    key = '"chunked_prefill_size": 8192,'
    assert text.count(key) == 1
    wide_ready = text.replace(key, '"chunked_prefill_size": 12288,', 1)
    compile(wide_ready, ready.as_posix(), "exec")
    specs = shlex.split(launch.read_text())
    control = shlex.split((reference / "launch.sh").read_text())
    assert control[-1] == specs[-1] and specs[-1].count(NARROW) == 1
    assert FEATURE not in specs
    args = specs[-1].split()
    assert args[args.index("--tp-size")+1] == "16" and args[args.index("--dp-size")+1] == "4"
    specs[-1] = specs[-1].replace(NARROW, WIDE, 1)
    image = specs.index(compact.IMAGE)
    specs[image:image] = ["-e", FEATURE]
    changes = render(stage)
    transition = stage / "graph-query-transition.json"
    metadata = json.loads(transition.read_bytes())
    backend = Path("overlay/a3_backend_candidate.py")
    assert metadata["candidate_backend_sha256"] == FILE_PINS[backend][0]
    recorded = json.loads(review.read_bytes())
    assert recorded["formal_launch_sha256"] == compact.digest(launch)
    for file, source in changes.items():
        (stage / file).write_text(source)
    metadata["candidate_backend_sha256"] = compact.digest(stage / backend)
    transition.write_text(json.dumps(metadata, indent=2) + "\n")
    launch.write_text(shlex.join(specs) + "\n")
    recorded["formal_launch_sha256"] = compact.digest(launch)
    review.write_text(json.dumps(recorded, indent=2) + "\n")
    manifest = stage / "inputs.sha256"
    pins = {name.strip():digest for digest, name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    for file in (*changes, Path(launch.name), Path(review.name), Path(transition.name)):
        pins[file.as_posix()] = compact.digest(stage / file)
    manifest.write_text("".join(f"{pins[key]}  {key}\n" for key in sorted(pins)))
    ready.write_text(wide_ready)
    for script in ("launch.sh","run_sglang_a3_tail_formal.sh"):
        subprocess.run(["bash", "-n", script], cwd=stage, check=True)
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", manifest.name], cwd=stage, check=True)
    result = {
        "tested_input_tokens":65536,"prior_accepted_sha256":BASE_ACCEPTED,
        "feature_flag":FEATURE,"chunked_prefill":[32768,49152],
        "prior_launch_sha256":compact.digest(reference / "launch.sh"),
        "formal_launch_sha256":recorded["formal_launch_sha256"],
        "input_manifest_sha256":compact.digest(manifest),
        "readiness_check_sha256":compact.digest(ready),
        "expected_effective_chunk_tokens":12288,
        "rendered_sources":{name.as_posix():pins[name.as_posix()] for name in changes},
        "pinned_source_control_sha256":proof["candidate_launch_sha256"],
    }
    (stage / "wide48-proof.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","reference"):
        p.add_argument(arg,type=Path)
    print(json.dumps(stage(**{k:v.resolve(strict=True) for k,v in vars(p.parse_args()).items()}),indent=2))
