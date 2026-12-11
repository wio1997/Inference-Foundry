"""Bind per-forward WQ_B collection to the validated local-query SGLang arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess


MODEL = Path("swa-tail-overlay/deepseek_v4.py")
MODEL_SHA = "0722ec029ee2be2f7b7fc35ffcd13265a7b6661c4476d10e7b8d7a243fe14ca0"
BACKEND = Path("overlay/a3_backend_candidate.py")
BACKEND_SHA = "9a7510da9cbb9311d65c8481227bc3e37d23a4fb46f8f51a0dbf91a249ae58d2"
FLAG = "SGLANG_TASK18_STREAM_PREFILL_WQ_B=1"


STREAMED = '''    def _stream_prefill_wq_b(self, q_lora, batch):
        import torch.distributed as dist
        from types import SimpleNamespace

        group = get_parallel().attn_tp_group.device_group
        rank_weight = self.wq_b.weight
        rank_scale = self.wq_b.weight_scale.reshape(-1).contiguous()
        stream = torch.npu.current_stream(q_lora.device)
        workspace = getattr(batch, '_task18_streamed_wqb', None)
        if workspace is None or workspace[0] != stream:
            dense_bank = torch.empty((32768, 1280), dtype=torch.int8, device=rank_weight.device)
            scales = torch.empty(32768, dtype=rank_scale.dtype, device=rank_scale.device)
            workspace = (stream, dense_bank, scales)
            batch._task18_streamed_wqb = workspace
        _, dense_bank, scales = workspace
        local_weight = torch_npu.npu_format_cast(rank_weight, 2).T.contiguous()
        dist.all_gather_into_tensor(dense_bank, local_weight, group=group)
        dist.all_gather_into_tensor(scales, rank_scale, group=group)
        packed = torch_npu.npu_format_cast(dense_bank.T.contiguous(), 29)
        full = SimpleNamespace(weight=packed, weight_scale=scales)
        if self._prefill_local_query_hits == 1 or self._prefill_local_query_hits % 16 == 0:
            logger.info('TASK18_STREAM_PREFILL_WQ_B_HIT rank=%d layer=%d hits=%d',
                        get_parallel().tp_rank, self.layer_id, self._prefill_local_query_hits)
        return self.wq_b.scheme.kernel.apply(full, q_lora.contiguous())

'''


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one pinned production source anchor: {old!r}")
    return source.replace(old, new, 1)


def model_code(source):
    source = once(source, "        self.prefill_wq_b = None\n",
                  "        self.prefill_wq_b = None\n        self._prefill_wqb_streamed = False\n")
    resident = '''            self.prefill_wq_b = ReplicatedLinear(
                self.q_lora_rank, self.n_heads * self.head_dim,
                bias=False, quant_config=quant_config, prefix=add_prefix('wq_b', prefix),
            )
'''
    streamed = '''            self._prefill_wqb_streamed = os.environ.get('SGLANG_TASK18_STREAM_PREFILL_WQ_B') == '1'
            if not self._prefill_wqb_streamed:
''' + "".join("    " + line for line in resident.splitlines(keepends=True))
    source = once(source, resident, streamed)
    source = once(source, "        if (self.prefill_wq_b is None or q_out is not None or self.use_mega_attention\n",
                  "        if ((self.prefill_wq_b is None and not self._prefill_wqb_streamed)\n"
                  "                or q_out is not None or self.use_mega_attention\n")
    vote = """            differs = torch.ne(reference.view(torch.int16), contiguous.view(torch.int16)).any().to(torch.int32)
            dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=group)
"""
    source = once(source, vote, vote.replace("            dist.all_reduce", '''            if self._prefill_wqb_streamed:
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import NPUW8A8Int8DynamicLinearMethod

                weight = self.wq_b.weight
                scale = getattr(self.wq_b, 'weight_scale', None)
                kernel = getattr(getattr(self.wq_b, 'scheme', None), 'kernel', None)
                available = (
                    isinstance(kernel, NPUW8A8Int8DynamicLinearMethod)
                    and tuple(weight.shape) == (1280, 8192) and weight.dtype == torch.int8
                    and torch_npu.get_npu_format(weight) == 29
                    and scale is not None and scale.numel() == 8192 and scale.dtype == torch.bfloat16
                    and dist.get_world_size(group) == 4
                )
                if not available:
                    differs.fill_(1)
            dist.all_reduce'''))
    marker = "    def _forward_prepare(\n"
    source = once(source, marker, STREAMED + marker)
    call = "                q, _ = self.prefill_wq_b(q_lora[local_rows])\n"
    source = once(source, call, '''                if self._prefill_wqb_streamed:
                    q = self._stream_prefill_wq_b(q_lora[local_rows], forward_batch)
                else:
                    q, _ = self.prefill_wq_b(q_lora[local_rows])
''')
    compile(source, MODEL.as_posix(), "exec")
    return source


def stage(arm):
    model = arm / MODEL
    assert digest(model) == MODEL_SHA and digest(arm / BACKEND) == BACKEND_SHA
    assert not any((arm / name).exists() for name in ("formal.phase", "formal.exit", "streamed-wqb-binding.json"))
    launch = arm / "launch.sh"
    args = shlex.split(launch.read_text())
    assert args.count("SGLANG_TASK18_LOCAL_PREFILL_QUERY=1") == 1 and FLAG not in args
    assert "SGLANG_TASK18_COMPACT_WO_A=1" not in args
    before = digest(launch)
    entrypoint = args.index("--entrypoint")
    args[entrypoint:entrypoint] = ["-e", FLAG]
    launch.write_text(shlex.join(args) + "\n")
    model.write_text(model_code(model.read_text()))
    review = arm / "launch-review.json"
    data = json.loads(review.read_bytes())
    assert data["formal_launch_sha256"] == before
    data["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(data, indent=2) + "\n")
    manifest = arm / "inputs.sha256"
    entries = {name.strip(): pin for pin, name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    for path in (model, launch, review):
        entries[path.relative_to(arm).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=arm, check=True)
    return {"original_launch_sha256": before, "candidate_launch_sha256": digest(launch),
            "candidate_model_sha256": digest(model), "candidate_inputs_sha256": digest(manifest),
            "source_model_sha256": MODEL_SHA, "backend_sha256": BACKEND_SHA, "flag": FLAG}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.stage.resolve(strict=True)), indent=2))
