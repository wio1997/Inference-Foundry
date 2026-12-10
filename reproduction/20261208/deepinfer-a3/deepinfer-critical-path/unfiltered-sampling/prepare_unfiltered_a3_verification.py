"""Enable the measured kernel path only for proven unfiltered A3 verification."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_unfiltered_a3_sampler import prepare as prepare_kernel


ANCHORS = {
    "sampler.py": (
        "81205a12e860041ffa904321b852db2d048bc038bb07d494dbb78b44b522d9a9",
        (
            ("from deepinfer import envs", "from deepinfer import PLATFORM, envs"),
            ("        self.force_topk = envs.DEEPINFER_SAMPLER_FORCE_TOPK\n",
             "        self.force_topk = envs.DEEPINFER_SAMPLER_FORCE_TOPK\n"
             "        self._unfiltered_a3_seen = False\n"),
            ("            speculative_inputs = driver_inputs.speculative\n            logits = Movable(logits)",
             """            speculative_inputs = driver_inputs.speculative
            unfiltered = (
                PLATFORM.tilelang_ops_backend == "asc910c"
                and speculative_inputs is not None
                and not self.force_topk
                and req_cnt > 0
                and seq_metadata_list is not None
                and len(seq_metadata_list) == req_cnt
                and all(
                    params.top_p == 1.0 and params.top_k == -1
                    for params in (sequence.sampling_params for sequence in seq_metadata_list)
                )
            )
            if unfiltered and not self._unfiltered_a3_seen:
                logger.info("A3 speculative verification bypasses disabled top-p and top-k")
                self._unfiltered_a3_seen = True
            logits = Movable(logits)"""),
            ("                mtp_info_pool=mtp_module.mtp_info_pool if mtp_module is not None else None,\n",
             "                mtp_info_pool=mtp_module.mtp_info_pool if mtp_module is not None else None,\n"
             "                unfiltered=unfiltered,\n"),
            ("        mtp_info_pool: MTPInfoPool | None,\n    ) -> tuple[",
             "        mtp_info_pool: MTPInfoPool | None,\n        *,\n        unfiltered: bool = False,\n    ) -> tuple["),
            ("            row_to_req=row_to_req,\n", "            unfiltered=unfiltered,\n            row_to_req=row_to_req,\n"),
        ),
    ),
    "sampler_utils.py": (
        "35bdfd873865375cbf834258543e54ea7a1dbb860767412b8b8e44bea1b296b9",
        (
            ('    tag: str = "default",\n', '    tag: str = "default",\n    unfiltered: bool = False,\n'),
            ("        tag=tag,\n", "        tag=tag,\n        unfiltered=unfiltered,\n"),
        ),
    ),
    "tilelang_ops/fused_sample.py": (
        "f43ac934284d15f708a0aa07aaa8fff7daa257984e311ca554bd9dbea89e5e1d",
        (
            ('def fused_sample(\n    logits: torch.Tensor,\n'
             '    sampling_inputs: LogitsTransformInputs | SamplingKernelInputs,\n    *,\n    tag: str = "default",\n',
             'def fused_sample(\n    logits: torch.Tensor,\n'
             '    sampling_inputs: LogitsTransformInputs | SamplingKernelInputs,\n    *,\n    tag: str = "default",\n'
             '    unfiltered: bool = False,\n'),
            ("        do_reject_sampling,\n    )\n    kernel(",
             "        do_reject_sampling,\n"
             '        **({"unfiltered": True} if unfiltered and PLATFORM.tilelang_ops_backend == "asc910c" else {}),\n'
             "    )\n    kernel("),
        ),
    ),
}


def stage(layers, output):
    outgoing = {}
    for relative, (expected, changes) in ANCHORS.items():
        source = (layers / relative).read_bytes()
        if sha256(source).hexdigest() != expected:
            raise ValueError(f"Unexpected sampler integration preimage: {relative}")
        text = source.decode()
        for before, after in changes:
            if text.count(before) != 1:
                raise ValueError(f"Unexpected sampler integration anchor in {relative}: {before}")
            text = text.replace(before, after, 1)
        compile(text, relative, "exec")
        outgoing[relative] = text.encode()

    architecture = "tilelang_ops/asc910c/fused_sample.py"
    with TemporaryDirectory(dir=output) as temp:
        prepared = Path(temp) / "fused_sample.py"
        prepare_kernel(layers / architecture, prepared)
        outgoing[architecture] = prepared.read_bytes()

    for relative, data in outgoing.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
    return {relative: sha256(data).hexdigest() for relative, data in outgoing.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.layers.resolve(strict=True), args.output.resolve(strict=True)), indent=2))
