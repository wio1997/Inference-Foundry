"""Use each formal AllReduce configuration for one-stream DSpark diagnostics."""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from stage_cold64_greedy_replay import CONTROL, DIAGNOSTIC, INPUTS, LAUNCH, NEXT, START, fixtures
from stage_cold64_layer_replay import IMAGE
from stage_cold64_row_scatter_formal import stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


FILES = ("probe_cold64_greedy_replay.py", "probe_cold64_verify_prefix.py")
WORST_SCOPED_REFILL = "5eb392644a94021cf31fca711becf37ecd27c681d26adceb498273e4969d21f3"


def prepare(control, destination, scoped, native_tail=False, target_verify_aicpu=False,
            draft_wob_source=None, prefill_kv_source=None, target_verify_fp32=False,
            first_draft_source=None, draft_stage_source=None, mtp0_fp32_source=None, draft_attention_linear_source=None):
    reduction_variants = sum(map(bool, (target_verify_aicpu, target_verify_fp32, draft_wob_source, mtp0_fp32_source)))
    if reduction_variants and not (scoped and native_tail):
        raise ValueError("Phase-specific reduction replay requires the scoped native-tail configuration")
    if reduction_variants > 1:
        raise ValueError("Choose a single reduction change for the replay")
    taps = sum(map(bool, (prefill_kv_source, first_draft_source)))
    if taps and (not native_tail or reduction_variants or taps > 1):
        raise ValueError("Choose one observation on the unmodified native-tail reduction arms")
    if draft_stage_source and not first_draft_source:
        raise ValueError("Draft stage snapshots require the first-proposal reader")
    if draft_attention_linear_source and not draft_stage_source:
        raise ValueError("Draft attention snapshots require the draft stage reader")
    proof = stage(control, destination, CONTROL, LAUNCH, INPUTS, row_scatter=False,
                  scoped_all_reduce=scoped, target_verify_fp32=target_verify_fp32)
    directory = destination / "runtime/greedy-replay"
    directory.mkdir()
    files = FILES + (("probe_cold64_native_verify_tail.py",) if native_tail else ())
    for name in files:
        shutil.copy2(Path(__file__).with_name(name), directory / name)
    fixture = directory / "fixtures.json"
    fixture.write_text(json.dumps(fixtures(control, WORST_SCOPED_REFILL) if native_tail else fixtures(control)))
    shell = destination / "run_sglang_a3_tail_formal.sh"
    text = shell.read_text()
    begin, end = text.index(START), text.index(NEXT)
    assert text.count(START) == text.count(NEXT) == 1 and begin < end
    assert DIAGNOSTIC.count(FILES[0]) == 1
    workload = files[-1]
    shell.write_text(text[:begin] + DIAGNOSTIC.replace(FILES[0], workload) + text[end:])
    manifest = destination / "inputs.sha256"
    entries = read_manifest(manifest)
    changed = [*(directory / name for name in files), fixture, shell]
    if target_verify_aicpu:
        from prepare_cold64_target_verify_aicpu import bind_verify_hc, bind_verify_model

        for name, bind in (("deepseek_v4.py", bind_verify_model), ("hc_row_shard.py", bind_verify_hc)):
            relative, = (key for key in proof["changed_files"] if Path(key).name == name)
            path = destination / relative
            assert digest(path) == proof["changed_files"][relative]
            patched = bind(path.read_text())
            compile(patched, name, "exec")
            path.write_text(patched)
            proof["changed_files"][relative] = digest(path)
            changed.append(path)
    if native_tail:
        launcher = destination / "launch.sh"
        command = shlex.split(launcher.read_text())
        assert not any(arg.startswith("SGLANG_DSPARK_DEBUG_DUMP=") for arg in command)
        position = command.index(IMAGE)
        command[position:position] = ["-e", "SGLANG_DSPARK_DEBUG_DUMP=core,reqs"]
        if first_draft_source:
            from prepare_cold64_first_draft_boundary import DESTINATION, bind_first_draft_boundary

            assert not any(arg.endswith(f":{DESTINATION}:ro") for arg in command)
            staged_proposal = directory / Path(DESTINATION).name
            staged_proposal.write_text(
                bind_first_draft_boundary(first_draft_source.read_bytes(), stage_snapshots=bool(draft_stage_source))
            )
            command[position:position] = ["-v", f"{staged_proposal}:{DESTINATION}:ro"]
            proof["changed_files"][staged_proposal.relative_to(destination).as_posix()] = digest(staged_proposal)
            changed.append(staged_proposal)
        if draft_attention_linear_source:
            from prepare_cold64_first_draft_boundary import LINEAR_DESTINATION, bind_wo_b_linear

            assert not any(arg.endswith(f":{LINEAR_DESTINATION}:ro") for arg in command)
            staged_linear = directory / Path(LINEAR_DESTINATION).name
            staged_linear.write_text(bind_wo_b_linear(draft_attention_linear_source.read_bytes()))
            command[position:position] = ["-v", f"{staged_linear}:{LINEAR_DESTINATION}:ro"]
            proof["changed_files"][staged_linear.relative_to(destination).as_posix()] = digest(staged_linear)
            changed.append(staged_linear)
        if draft_wob_source or prefill_kv_source or draft_stage_source or mtp0_fp32_source:
            from prepare_cold64_draft_wob_aicpu import DRAFT_DESTINATION, DRAFT_MODEL_PIN

            original_draft = draft_wob_source or prefill_kv_source or draft_stage_source or mtp0_fp32_source
            assert digest(original_draft) == DRAFT_MODEL_PIN
            mounts = {Path(arg.split(":", 1)[0]) for i, arg in enumerate(command)
                      if i > 0 and command[i - 1] == "-v" and arg.endswith(f":{DRAFT_DESTINATION}:ro")}
            if mounts:
                patched_draft, = mounts
                patched_draft.resolve(strict=True).relative_to(destination)
                assert not patched_draft.is_symlink() and digest(patched_draft) == DRAFT_MODEL_PIN
            else:
                patched_draft = directory / Path(DRAFT_DESTINATION).name
                command[position:position] = ["-v", f"{patched_draft}:{DRAFT_DESTINATION}:ro"]
            if draft_wob_source:
                from prepare_cold64_draft_wob_aicpu import bind_draft_wob

                source = bind_draft_wob(original_draft.read_text())
            elif prefill_kv_source:
                from prepare_cold64_prefill_kv_trace import bind_prefill_kv_trace

                source = bind_prefill_kv_trace(original_draft.read_text())
            elif mtp0_fp32_source:
                from prepare_cold64_draft_wob_aicpu import bind_first_stage_fp32

                source = bind_first_stage_fp32(original_draft.read_text())
            else:
                from prepare_cold64_first_draft_boundary import bind_draft_stage_model

                source = bind_draft_stage_model(original_draft.read_bytes(),
                                                attention_snapshots=bool(draft_attention_linear_source))
            compile(source, patched_draft.name, "exec")
            patched_draft.write_text(source)
            proof["changed_files"][patched_draft.relative_to(destination).as_posix()] = digest(patched_draft)
            changed.append(patched_draft)
        if draft_wob_source:
            from prepare_cold64_target_verify_aicpu import bind_scoped_graph_hc

            relative, = (name for name in proof["changed_files"] if Path(name).name == "hc_row_shard.py")
            hc = destination / relative
            assert digest(hc) == proof["changed_files"][relative]
            source = bind_scoped_graph_hc(hc.read_text(), draft_wob=True)
            compile(source, hc.name, "exec")
            hc.write_text(source)
            proof["changed_files"][relative] = digest(hc)
            changed.append(hc)
        launcher.write_text(shlex.join(command) + "\n")
        review = destination / "launch-review.json"
        details = json.loads(review.read_bytes())
        details["formal_launch_sha256"] = digest(launcher)
        review.write_text(json.dumps(details, indent=2) + "\n")
        proof["candidate_launch_sha256"] = digest(launcher)
        changed.extend((launcher, review))
    for path in changed:
        entries[path.relative_to(destination).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(shell)], check=True)
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", manifest.name], cwd=destination, check=True)
    return {**proof, "scope": "Direct-DP cold DSpark replay outside formal scoring.",
            "native_tail_dump": native_tail, "target_verify_aicpu": target_verify_aicpu,
            "target_verify_fp32": target_verify_fp32,
            "draft_wob_aicpu": draft_wob_source is not None,
            "prefill_kv_trace": prefill_kv_source is not None,
            "first_draft_trace": first_draft_source is not None,
            "draft_stage_snapshots": draft_stage_source is not None,
            "mtp0_fp32_reduction": mtp0_fp32_source is not None,
            "draft_attention_snapshots": draft_attention_linear_source is not None,
            "workload_sha256": digest(directory / workload)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--scoped", action="store_true")
    p.add_argument("--native-tail", action="store_true")
    p.add_argument("--target-verify-aicpu", action="store_true")
    p.add_argument("--target-verify-fp32", action="store_true")
    p.add_argument("--draft-wob-source", type=Path)
    p.add_argument("--prefill-kv-source", type=Path)
    p.add_argument("--first-draft-source", type=Path)
    p.add_argument("--draft-stage-source", type=Path)
    p.add_argument("--mtp0-fp32-source", type=Path)
    p.add_argument("--draft-attention-linear-source", type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.control.resolve(strict=True), a.destination.resolve(strict=True),
                             a.scoped, a.native_tail, a.target_verify_aicpu, a.draft_wob_source,
                             a.prefill_kv_source, a.target_verify_fp32, a.first_draft_source,
                             a.draft_stage_source, a.mtp0_fp32_source, a.draft_attention_linear_source),
                     indent=2))
