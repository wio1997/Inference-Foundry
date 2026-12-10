"""Stage ordered Engram Prefill lookahead on the selected cold-32K SGLang arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_fuseep_batch_validation_formal import immutable_inputs


CONTROL = "48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6"
QUALITY = "2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5"
MODEL = "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe"
CONTAINER_MODEL = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def edit_model(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Expected one model anchor: {old.strip().splitlines()[0]}")
        source = source.replace(old, new, 1)

    edit(
        """    def _prefetch_engram_rows(
        self,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        cp_extend: bool,
    ):
""",
        """    def _prefetch_engram_rows(
        self,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        cp_extend: bool,
        layer_ids: Optional[tuple[int, ...]] = None,
    ):
""",
    )
    edit(
        """        for layer_id in reversed(self.engram_layout.layer_ids):
""",
        """        for layer_id in reversed(self.engram_layout.layer_ids if layer_ids is None else layer_ids):
""",
    )
    edit(
        """            return layer_id, rows, ready
""",
        """            if layer_ids is not None:
                seen = getattr(self, "_ordered_engram_prefetch_logged", set())
                if layer_id not in seen:
                    logger.info(
                        "TASK18 ordered Engram lookahead rank=%d layer=%d rows=%d",
                        torch.distributed.get_rank(), layer_id, hash_ids.shape[0],
                    )
                    seen.add(layer_id)
                    self._ordered_engram_prefetch_logged = seen
            return layer_id, rows, ready
""",
    )
    edit(
        """        prefetched_engram = self._prefetch_engram_rows(hash_ids, forward_batch, cp_extend)
""",
        """        stop = self.end_layer if self.late_layer_start is None else self.late_layer_start
        ordered_engram_prefetch = (
            self.engram_lookup_stream is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
            and tuple(self.engram_layout.layer_ids) == (1, 14)
            and self.start_layer <= 1 < 14 < stop
        )
        prefetched_engram = self._prefetch_engram_rows(
            hash_ids, forward_batch, cp_extend, (1,) if ordered_engram_prefetch else None
        )
""",
    )
    edit(
        """                del prefetched_rows
                state = state.with_residual(
""",
        """                del prefetched_rows
                if ordered_engram_prefetch and i == 1:
                    prefetched_engram = self._prefetch_engram_rows(hash_ids, forward_batch, cp_extend, (14,))
                state = state.with_residual(
""",
    )
    return source


def stage(control, treatment):
    assert (control / "formal.exit").read_text().strip() == "0"
    assert digest(control / "launch.sh") == CONTROL
    assert digest(control / "fixed-answer-32768.json") == QUALITY
    assert not any(treatment.iterdir())
    original = shlex.split((control / "launch.sh").read_text())
    assert original[:2] == ["docker", "run"] and "SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1" in original
    prefix = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    source, = (Path(arg[len(prefix):]).relative_to("/task") for arg in original if arg.startswith(prefix))
    plan = json.loads((control / "runtime" / source).read_text())
    output = Path(plan["output_dir"]).relative_to("/task")
    files, cache = immutable_inputs(control, treatment, original, output)

    args = list(original)
    name = f"task18-sglang-engram-ordered-{treatment.name.rsplit('.', 1)[-1]}"
    name_at = args.index("--name") + 1
    label_at, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[name_at], args[label_at] = name, f"task18.run={name}"
    model_paths = []
    for i, arg in enumerate(args):
        if i and args[i - 1] == "-v":
            local, inside, *flags = arg.split(":")
            origin = Path(local)
            if origin.is_relative_to(control):
                candidate = treatment / origin.relative_to(control)
                if origin.is_dir():
                    candidate.mkdir(parents=True, exist_ok=True)
                candidate.resolve(strict=True).relative_to(treatment)
                args[i] = ":".join([str(candidate), inside, *flags])
                if inside == CONTAINER_MODEL:
                    assert flags == ["ro"] and not candidate.is_symlink()
                    model_paths.append(candidate)
    model, = model_paths
    assert digest(model) == MODEL
    modified = edit_model(model.read_text())
    compile(modified, str(model), "exec")
    model.write_text(modified)
    assert len(original) == len(args)
    assert all(before == after or i in (name_at, label_at)
               or (args[i - 1] == "-v" and before.replace(f"{control}/", f"{treatment}/", 1) == after)
               for i, (before, after) in enumerate(zip(original, args)))
    launcher = treatment / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    (treatment / "name").write_text(name + "\n")
    review_path = treatment / "launch-review.json"
    review = json.loads(review_path.read_text())
    review["formal_launch_sha256"] = digest(launcher)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    manifest = treatment / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    relative_model = model.relative_to(treatment).as_posix()
    for entry in ("name", "launch.sh", "launch-review.json", relative_model):
        entries[entry] = digest(treatment / entry)
    manifest.write_text("".join(f"{entries[entry]}  {entry}\n" for entry in sorted(entries)))
    (treatment / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=treatment, check=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    return {
        "reference_launch_sha256": CONTROL, "candidate_launch_sha256": digest(launcher),
        "reference_model_sha256": MODEL, "candidate_model_sha256": digest(model),
        "model_path": relative_model, "same_serving_args": True,
        "frozen_input_files": files, "compile_seed_files": cache,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "treatment"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.treatment.resolve(strict=True)), indent=2))
