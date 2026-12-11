"""Stage exact eager SparseFlashMla plan reuse on the admitted SGLang recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from textwrap import indent


BACKEND = Path("overlay/a3_backend_candidate.py")
SHARD = Path("runtime/continuation_G86_prefill_query_exchange_20261115/candidate/smla_query_parallel.py")
PINS = {
    BACKEND: "c5f1f7d9c1933db385be0a74e3d68b9dbf261e948c05d411694aecdaa044075a",
    SHARD: "07d945ac42be487dce47ccff0ec19ccc5c8980b88c3bfcd3de9660907a7f2d37",
}

CACHE = '''
def cached_eager_sparse_plan(backend, device, key, build):
    if key is None:
        return build()
    import torch
    stream = torch.npu.current_stream(device)
    state = getattr(backend, '_eager_sparse_plan_cache', None)
    if state is None or state[0] != device or state[1] != stream:
        state = (device, stream, {})
        backend._eager_sparse_plan_cache = state
    plans = state[2]
    if key not in plans:
        plan = build()
        if len(plans) == 64:
            plans.pop(next(iter(plans)))
        plans[key] = plan
    else:
        hits = getattr(backend, '_eager_sparse_plan_hits', 0) + 1
        backend._eager_sparse_plan_hits = hits
        if hits % 32 == 0:
            import time
            from sglang.srt.runtime_context import get_parallel
            print('TASK18_SPARSE_PLAN_REUSE rank=%d hits=%d kind=%s wall_ns=%d'
                  % (get_parallel().tp_rank, hits, key[0], time.time_ns()), flush=True)
    return plans[key]


def full_sparse_plan_key(backend, fb, fm, rows, batch, max_q, end, replay):
    if (backend.graph_mode or backend._a3_tail_building or replay is not None
            or not fb.forward_mode.is_extend_without_speculative()
            or getattr(fb, 'encoder_swa_replay', False)
            or getattr(fb, 'attn_cp_metadata', None) is not None
            or batch != 1 or max_q != rows or rows != 8192 or end < rows
            or fm.ori_sparse_indices is not None or fm.ori_topk_length is not None
            or (fm.ori_mask_mode, fm.ori_win_left, fm.ori_win_right) != (4, 127, 0)
            or (backend._dsv4_q_head_num, backend._dsv4_head_dim, int(backend._v41_cfg.index_topk))
               != (16, 512, 512)):
        return None
    # With one unpadded request these inputs imply cu=[0,8192] and exact
    # seqused lengths [end], [end//ratio], [end%ratio]. Config is backend-owned.
    return end

'''


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one production anchor {before[:100]!r}")
    return source.replace(before, after, 1)


def render_shard(source):
    source = replace_once(source, "\nclass Workspace:", "\n" + CACHE + "class Workspace:")
    start = source.index("    cu = torch.tensor([0, 2048]")
    end = source.index("    return dict(plans=plans", start)
    body = source[start:end]
    rest = '''    def build_plans():
'''+indent(body, "    ")+'''        return plans

    plans = cached_eager_sparse_plan(backend, device, ('row-sharded', local_end, RATIOS), build_plans)
'''
    return source[:start] + rest + source[end:]


def render_backend(source):
    begin = "from smla_query_parallel import prepare as prepare_smla_parallel, run as run_smla_parallel\n"
    source = replace_once(source, begin, begin + "from smla_query_parallel import cached_eager_sparse_plan, full_sparse_plan_key\n")
    anchor = "            for ratio in (1,2):\n"
    source = replace_once(source, anchor,
        "            sparse_end=full_sparse_plan_key(self,fb,fm,T,bs,max_q,max_seq,replay)\n"
        "            if sparse_end is not None and int(buf.seq[0].item())!=sparse_end:\n"
        "                sparse_end=None\n" + anchor)
    start = source.index("                smla=bindings.sparse_metadata(")
    end = source.index("                old=buf.by_ratio.get(ratio)", start)
    call = source[start:end].replace("smla=", "value=", 1).replace(
        "cu_seqlens_q=buf.cu,seqused_ori_kv=swa_seq,seqused_cmp_kv=seq,\n"
        "                    cmp_residual_kv=residual,",
        "cu_seqlens_q=lengths[0],seqused_ori_kv=lengths[1],seqused_cmp_kv=lengths[2],\n"
        "                    cmp_residual_kv=lengths[3],",
        1,
    )
    assert "cu_seqlens_q=lengths[0]" in call
    holder = '''                sparse_key=None if sparse_end is None else ('full',sparse_end,ratio)

                def build_sparse_plan():
                    lengths=(buf.cu,swa_seq,seq,residual)
                    if sparse_key is not None:
                        lengths=tuple(value.clone() if value is not None else None for value in lengths)
'''+indent(call, "    ")+'''                    return value,lengths

                smla,_=cached_eager_sparse_plan(self,buf.seq.device,sparse_key,build_sparse_plan)
'''
    return source[:start]+holder+source[end:]


def render_pair(base):
    changes = {}
    for path, convert in ((BACKEND, render_backend), (SHARD, render_shard)):
        source = (base / path).read_bytes()
        assert sha256(source).hexdigest() == PINS[path], path
        changes[path] = convert(source.decode())
        compile(changes[path], str(path), "exec")
    return changes


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash):
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_formal

    changes = render_pair(control)
    proof = clone_formal(control, candidate, accepted_hash, launch_hash, inputs_hash,
                         build_backend=lambda _: changes[BACKEND],
                         verify_backend=lambda _: {"compiles_with_exact_source": True},
                         run_label="eager-sparse-metadata-reuse")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    path = candidate / SHARD
    assert path.resolve().is_relative_to(candidate.resolve()) and not path.is_symlink()
    if path.exists():
        assert sha256(path.read_bytes()).hexdigest() == PINS[SHARD]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(changes[SHARD])
    entries[SHARD.as_posix()] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_backend_sha256": entries[BACKEND.as_posix()],
            "row_shard_sha256": entries[SHARD.as_posix()], "reference_row_shard_sha256": PINS[SHARD]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate"):
        parser.add_argument(key, type=Path)
    for key in ("accepted_hash", "launch_hash", "inputs_hash"):
        parser.add_argument(key)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
