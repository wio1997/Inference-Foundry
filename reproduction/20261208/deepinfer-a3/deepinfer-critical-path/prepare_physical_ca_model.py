"""Prepare the pinned DeepInfer model and benchmark entry for one A3 experiment."""

import hashlib
import json
from pathlib import Path
import shutil
import sys


ATTN = Path("deepinfer/model_executor/models/v4_modules/attn.py")
OPS = Path("deepinfer/ascend_910c/ops")
ATTN_SHA = "24c18a192614d8c96567b971bd52af4abbd4501551a34f23f1eecb74ba91bddc"
LAUNCH_SHA = "1e352ca05b0f423c5e888be29c6119c0922b696e87787cd945708aa917c55352"
BASE_OVERLAY_SHA = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"Unexpected source hash for {path.name}")


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Missing or ambiguous model anchor: {anchor[:100]!r}")
    return code.replace(anchor, replacement, 1)


def prepare_attention(source):
    verify(source, ATTN_SHA)
    code = source.read_text()
    marker = "        self.window_size = attn_module.window_size[0]\n"
    code = replace_once(code, marker, marker + """        self.use_physical_ca = (
            PLATFORM.is_ascend_910c and os.environ.get("DEEPINFER_TASK18_PHYSICAL_CA") == "1"
            and self.kv_compress_ratio == 2 and self.is_sparse and self.use_swa
            and self.layer_cfg.get("index_topk") == 512 and self.num_heads == 64 and self.qk_head_dim == 512
        )
        self._physical_ca_calls = 0
""")
    marker = """                total_kv = total_k_swa_cached + total_k_swa_cur + total_k_compressed
                main_kv_offset = total_k_swa_cached + total_k_swa_cur
"""
    code = replace_once(code, marker, """                main_kv_offset = total_k_swa_cached + total_k_swa_cur
                # The sharing topology fixes CA geometry within each segment and
                # keeps a segment from straddling the YoCo compaction boundary.
                physical_ca = (self.use_physical_ca and not yoco_full_kv_stored
                               and 0 < q_b.size(0) <= 2048 and total_k_compressed > 0)
                total_kv = main_kv_offset if physical_ca else main_kv_offset + total_k_compressed
""")
    marker = """            load_paged_kv_cache(
                kv_cache.ca_cache,
                input_metadata.load_segments_ca[self.ratio_key],
                total_k_compressed,
                out=kv[total_k_swa_cached + total_k_swa_cur :],
            )  # [total_k_compressed, 1, qk_head_dim]
"""
    code = replace_once(code, marker, "            if not physical_ca:\n" + "".join("    " + line for line in marker.splitlines(True)))
    marker = """            context = self._prefill_attention(
                q_b,
                kv,
                kv_ca_index,
                kv_swa_full_index if self.use_swa else None,
                total_k_swa_cached,
                total_k_swa_cur,
                input_metadata,
            )
"""
    code = replace_once(code, marker, """            if physical_ca:
                from deepinfer.ascend_910c.ops.attention_prefill_physical_ca import prefill_physical_ca

                _, second_last_layer, same_layers = get_enable_timer_layer(self.layer_idx)
                with cuda_timer.record("prefill_core_attn", enabled=self.layer_idx == second_last_layer, scale=len(same_layers)):
                    context = prefill_physical_ca(
                        q_b, kv, kv_cache.ca_cache, kv_swa_full_index, kv_ca_index,
                        input_metadata.load_segments_ca[self.ratio_key], total_k_compressed, self.softmax_scale,
                        self.attn_sink_params, input_metadata.backend_schedule_metadata,
                    )
                self._physical_ca_calls += 1
                if self._physical_ca_calls in (1, 128):
                    import logging

                    logging.getLogger(__name__).info(
                        "DEEPINFER_PHYSICAL_CA layer=%d call=%d query_rows=%d ca_tokens=%d packed_bytes=%d",
                        self.layer_idx, self._physical_ca_calls, q_b.size(0), total_k_compressed,
                        kv_cache.ca_cache.shape[-1],
                    )
            else:
""" + "".join("    " + line for line in marker.splitlines(True)))
    compile(code, ATTN.name, "exec")
    return code


def prepare_launcher(source):
    verify(source, LAUNCH_SHA)
    code = source.read_text()
    anchor = 'ionice -c 3 nice -n 15 python3 -B "$root/seed_retained_metadata_quality.py" "$TASK18_DEEPINFER_QUALITY_SOURCE" "$packed_overlay" "$out"\n'
    code = replace_once(code, anchor, """ionice -c 3 nice -n 15 python3 -B "$launcher_dir/seed_physical_ca.py" \
  "$TASK18_DEEPINFER_PHYSICAL_CA_SEED" "$out" "$launcher_dir/model-overlay.json"
cp -- "$launcher_dir/model-overlay.json" "$out/model-overlay.json"
""")
    anchor = '    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n'
    code = replace_once(code, anchor, anchor + '    -e DEEPINFER_TASK18_PHYSICAL_CA=1\n')
    anchor = 'run_pointer=log/active-deepinfer-pr285-single.txt\n'
    code = replace_once(code, anchor, 'run_pointer=log/active-deepinfer-task18-physical-ca.txt\n')
    marker = 'python3 "$benchmark_runner" --task-root "$root" --engine deepinfer --deepinfer-revision pr285 \\\n'
    code = replace_once(code, marker, 'benchmark_exit=0\n' + marker)
    marker = '  --phase-seconds "$phase_seconds" "${profile_args[@]}"\n'
    code = replace_once(code, marker, """  --phase-seconds "$phase_seconds" "${profile_args[@]}" || benchmark_exit=$?
docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - physical-ca-packed --input-tokens 131072 \
  --url http://127.0.0.1:18538/v1/completions <"$launcher_dir/probe_deepinfer_head32_quality.py" >"$out/quality.json.next"
mv -- "$out/quality.json.next" "$out/quality.json"
python3 -B - "$out/quality.json" <<'PY'
import json
from pathlib import Path
import sys

d = json.loads(Path(sys.argv[1]).read_bytes())
assert (len(d["cases"]), len(d["short_controls"]), d["input_tokens"]) == (16, 2, 131072)
assert all(row["exact_rendered_answer"] for name in ("cases", "short_controls") for row in d[name])
PY
exit "$benchmark_exit"
""")
    return code


def main(baseline, destination):
    assets = Path(__file__).resolve().parent
    verify(baseline / "packed-overlay.sha256", BASE_OVERLAY_SHA)
    tree = baseline / "packed-source"
    attention = prepare_attention(tree / ATTN)
    launch = prepare_launcher(baseline / "run_retained_formal.sh")
    destination.mkdir()
    shutil.copytree(tree, destination / "packed-source", symlinks=True)
    for name in ("packed-overlay.sha256", "attention_backend.py", "attention_prefill_packed.py",
                 "probe_deepinfer_head32_quality.py", "run_xllm_aisbench.py"):
        shutil.copy2(baseline / name, destination)
    shutil.copy2(assets / "seed_physical_ca.py", destination)
    target_tree = destination / "packed-source"
    (target_tree / ATTN).unlink()
    (target_tree / ATTN).write_text(attention)
    added = [OPS / name for name in ("attention_prefill_physical_ca.py", "merge_physical_ca.py")]
    for path in added:
        shutil.copy2(assets / path.name, target_tree / path)
    (destination / "run_physical_ca_formal.sh").write_text(launch)
    manifest = {
        "source_attn_sha256": ATTN_SHA,
        "source_launch_sha256": LAUNCH_SHA,
        "base_packed_overlay_sha256": BASE_OVERLAY_SHA,
        "files_sha256": {str(path): hash_file(target_tree / path) for path in [ATTN, *added]},
    }
    (destination / "model-overlay.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(value).resolve() for value in sys.argv[1:]))
