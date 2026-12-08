"""Build an isolated scoring runtime from the measured SGLang control."""

import argparse
import json
import os
from pathlib import Path
import shlex

from collect_sglang_standby_assets import files_for
from prepare_a3_tail_smoke_launch import digest, with_bounded_replay
from stage_sglang_two_donor_runtime import copy_verified, prepare_runtime_dirs


BENCHMARK_SHA256 = "c5dd079fddad43f675f9ff99984288a96e1fe4256132ce3f6bacb785fbe5a2bb"


def prepare_bounded_gate(benchmark, model):
    if digest(benchmark) != BENCHMARK_SHA256:
        raise ValueError("Unexpected SGLang benchmark gate source")
    config = json.loads((model / "config.json").read_bytes())["text_config"]
    if config["model_type"] != "deepseek_v41_text":
        raise ValueError("The bounded readiness calculation requires the DeepSeek-V4.1 text backbone")
    ratios = config["compress_ratios"][:config["num_hidden_layers"]]
    boundary = max(config["kv_source_layer_ids"])
    if not 0 < boundary < len(ratios):
        raise ValueError("Invalid full-span Prefill boundary")
    wide_qli = tuple(sorted({str(ratios[layer]) for layer in config["index_source_layer_ids"]
                             if layer < boundary and ratios[layer] in (1, 2)}))
    if not wide_qli:
        raise ValueError("No wide source QLI layers in the checkpoint")
    # The late half runs the short kernels in the same captured parameter cache.
    # Only the full-span prefix reaches wide attn/MLP projection per layer and
    # the 8192-row QLI comparison. Validate and freeze those exercised paths.
    wide_projection_count = 2 * boundary
    code = benchmark.read_text()
    replacements = {
        "if not after_warm:return\n": (
            "if not after_warm:return\n"
            "        assert cfg.get('enable_decoder_swa_bounded_replay') is True\n"
        ),
        "h['verified_parameter_count']==80 and h['cached_parameter_count']==86": (
            f"h['verified_parameter_count']==len(h['entries'])=={wide_projection_count} "
            f"and len({{entry['parameter_ptr'] for entry in h['entries']}})=={wide_projection_count} "
            "and h['cached_parameter_count']==86"
        ),
        "[80 if group=='projection_hits' else 86]*16": f"[{wide_projection_count} if group=='projection_hits' else 86]*16",
        "set(row['ratios'])=={'1','2'}": f"set(row['ratios'])==set({wide_qli!r})",
        "'actual 8192-row QLI warmup parity not complete'": "'actual full-span 8192-row QLI warmup parity not complete'",
    }
    for anchor, value in replacements.items():
        if code.count(anchor) != 1:
            raise ValueError(f"Unexpected benchmark gate anchor: {anchor.strip()}")
        code = code.replace(anchor, value, 1)
    compile(code, str(benchmark), "exec")
    benchmark.write_text(code)
    return {"full_span_layers": boundary, "wide_projection_parameters_per_rank": wide_projection_count,
            "full_span_qli_ratios": wide_qli, "benchmark_before_sha256": BENCHMARK_SHA256,
            "benchmark_after_sha256": digest(benchmark)}


def import_files(source, argv):
    pythonpath, = [entry.partition("=")[2] for entry in argv if entry.startswith("PYTHONPATH=")]
    files = set()
    for entry in pythonpath.split(":"):
        path = Path(entry)
        if not path.is_relative_to("/task"):
            continue
        folder = source / path.relative_to("/task")
        if not folder.is_dir():
            continue
        folder.resolve(strict=True).relative_to(source)
        for file in folder.rglob("*"):
            if file.is_file() and file.suffix in (".py", ".so") and "__pycache__" not in file.parts:
                files.add(file.relative_to(source))
    return files


def prepare(base, stage, name):
    argv = shlex.split(base.read_text())
    base_mount, = [arg for flag, arg in zip(argv, argv[1:]) if flag == "-v" and arg.split(":")[1] == "/task"]
    source = Path(base_mount.split(":")[0]).resolve(strict=True)
    runtime = stage / "runtime"
    runtime.mkdir(exist_ok=False)
    expected = json.loads((source / "asset-plan.json").read_bytes())["files"]
    datasets = json.loads((source / "datasets/manifest.json").read_bytes())["profiles"]
    dataset_digests = {Path(entry["path"]).relative_to("/task"): entry["sha256"] for entry in datasets}
    source_digests = {}
    import_sources = import_files(source, argv)
    for relative in sorted(set(files_for(source, base)) | dataset_digests.keys() | import_sources):
        original, target = source / relative, runtime / relative
        if relative in dataset_digests:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, target)  # immutable benchmark input, verified by the scoring runner
        elif original.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            # The measured runtime can contain overlay files created after the
            # asset plan. Benchmark configs still use their original gate.
            measured = digest(original)
            if relative.parts[0] == "configs" and str(relative) in expected and measured != expected[str(relative)]:
                raise ValueError(f"The benchmark config differs from the retained plan: {relative}")
            copy_verified(original, target, measured)
            source_digests[str(relative)] = measured
    for i in range(1, len(argv)):
        if argv[i - 1] != "-v":
            continue
        host, _, target = argv[i].partition(":")
        path = Path(host)
        if path.is_relative_to(source):
            relocated = runtime / path.relative_to(source)
            if not relocated.exists():
                raise ValueError(f"Missing copied runtime mount: {relocated.relative_to(runtime)}")
            argv[i] = f"{relocated}:{target}"
    if any(str(source) in arg for arg in argv):
        raise ValueError("A formal launch still refers to the control's writable tree")
    prepare_runtime_dirs(argv, runtime)
    (runtime / "combined_qli_validation").mkdir(exist_ok=True)
    with_bounded_replay(argv, stage, name)
    launch = stage / "launch.sh"
    launch.write_text(shlex.join(argv) + "\n")
    model_mount, = [arg for flag, arg in zip(argv, argv[1:]) if flag == "-v" and arg.split(":")[1] == "/model"]
    model = Path(model_mount.split(":")[0]).resolve(strict=True)
    if model != Path(json.loads((runtime / "assets-state.json").read_bytes())["model"]).resolve(strict=True):
        raise ValueError("The benchmark model differs from the serving model")
    bounded_gate = prepare_bounded_gate(runtime / "run_benchmark.py", model)
    (stage / "model.path").write_text(f"{model}\n")
    manifest = stage / "source-manifest.json"
    manifest.write_text(json.dumps(source_digests, indent=2) + "\n")
    return {"baseline_launch_sha256": digest(base), "formal_launch_sha256": digest(launch),
            "input_manifest_sha256": digest(runtime / "datasets/manifest.json"),
            "measured_source_manifest_sha256": digest(manifest),
            "python_import_sources_preserved": len(import_sources),
            "bounded_readiness_gate": bounded_gate,
            "new_runtime_has_no_audit_freeze_records": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.stage.resolve(), args.name), indent=2))
