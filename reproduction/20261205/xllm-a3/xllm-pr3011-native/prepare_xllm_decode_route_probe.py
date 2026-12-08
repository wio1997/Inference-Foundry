"""Render an opt-in Decode-route probe for the measured PR #3011 Python files."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


EXECUTOR = "fa4d2d293fe7b4e24b6fe6532bddd971aad81bb4adf72b9c96f20c9fd9d158c4"
RUNNER = "e223c4a2eb2067f3de0f6818de43b753014d6595e0aaea691a585e837a9ddc9b"
FLAG = "XLLM_TASK18_DECODE_ROUTE_PROBE"
REASONS = (
    "input_rank",
    "embedding_rows",
    "prefill_or_fixed_chunk",
    "private_swa_extra_inputs",
    "causal_request_shape",
    "moe_graph_not_capturable",
    "missing_group_tables",
    "expanded_metadata_error",
    "grouped_checkpoint_unsupported",
    "chunked_prefill",
    "missing_batch_bucket",
    "single_rank_layout",
    "collective_capture_window",
    "uncaptured_startup_shape",
    "decode_metadata_error",
    "incompatible_decode_metadata",
    "global_kv_length",
    "token_capacity_bucket",
)

EMIT = '''
    def _record_task18_decode_route(self, route, metadata, rows, start_ns,
                                    reasons=None, preparation=None):
        self._task18_route_events += 1
        end_ns = time.time_ns()
        phases = getattr(metadata, "dp_is_decode", ()) or ()
        if metadata.is_prefill or metadata.is_chunked_prefill:
            phase = "prefill"
        elif phases and not all(phases):
            phase = "mixed"
        else:
            phase = "decode"
        reason = reasons[-1] if reasons else "none"
        padded = preparation.padded_batch_size if preparation is not None else 0
        logger.info(
            "TASK18_DECODE_ROUTE step=%d phase=%s route=%s reason=%s rows=%d "
            "padded_rows=%d start_ns=%d end_ns=%d",
            self._task18_route_events, phase, route, reason, rows,
            padded, start_ns, end_ns,
        )

'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected a unique anchor: {old.strip()}")
    return text.replace(old, new, 1)


def prepare_executor(text):
    marker = "from __future__ import annotations\n"
    text = once(text, marker, marker + "\nimport os\nimport time\n")
    marker = "        self._serving_acl_graph_logged = False\n"
    text = once(text, marker, marker + f'''
        self._task18_decode_probe = (
            os.environ.get("{FLAG}") == "1"
            and type(self.model).__name__ == "DeepseekV41ForCausalLM"
        )
        self._task18_route_events = 0
''')
    marker = "    @torch.inference_mode()\n    def execute("
    text = once(text, marker, EMIT + marker)
    marker = "        graph_runner = (\n"
    text = once(text, marker, '''        trace = self._task18_decode_probe and not is_graph_warmup and self._task18_route_events < 4096
        trace_start_ns = time.time_ns() if trace else 0
        trace_reasons = [] if trace else None
''' + marker)
    marker = "                    input_ids, metadata, input_embedding, mtp_topk_indices, is_graph_warmup=is_graph_warmup\n"
    text = once(text, marker, '''                    input_ids, metadata, input_embedding, mtp_topk_indices,
                    is_graph_warmup=is_graph_warmup, trace_rejections=trace_reasons,
''')
    marker = "                    if not is_graph_warmup and not self._serving_acl_graph_logged:\n"
    text = once(text, marker, '''                    if trace:
                        self._record_task18_decode_route(
                            "graph", metadata, input_ids.numel(), trace_start_ns, preparation=preparation,
                        )
''' + marker)
    marker = "        return self.eager_runner.execute(\n            input_ids,\n"
    text = once(text, marker, "        output = self.eager_runner.execute(\n            input_ids,\n")
    marker = "            **visual_inputs,\n        )\n"
    return once(text, marker, marker + '''        if trace:
            route = "eager-rejected" if graph_runner is not None else "eager-no-runner"
            self._record_task18_decode_route(route, metadata, input_ids.numel(), trace_start_ns, trace_reasons)
        return output
''')


def prepare_runner(text):
    # Bind the labels to the guard order of the independently hashed source.
    tree = ast.parse(text)
    function, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and node.name == "prepare_execution")
    returns = sorted((node for node in ast.walk(function) if isinstance(node, ast.Return)), key=lambda node: node.lineno)
    none_returns = [node for node in returns if isinstance(node.value, ast.Constant) and node.value.value is None]
    delegated = [node for node in returns if isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Attribute)
                 and node.value.func.attr == "_prepare_request_execution"]
    if len(none_returns) != len(REASONS) or len(delegated) != 2:
        raise ValueError("The pinned graph admission guard structure differs")
    lines = text.splitlines(keepends=True)
    edits = {}
    for node, reason in zip(none_returns, REASONS):
        indent = " " * node.col_offset
        value = repr(reason)
        if reason == "collective_capture_window":
            value = 'f"collective_capture_window:{padded_batch_size}/{self._max_capture_tokens}"'
        if reason == "uncaptured_startup_shape":
            value = 'f"uncaptured_startup_shape:{padded_batch_size}/{padded_num_requests}"'
        edits[node.lineno - 1] = (indent + "if trace_rejections is not None:\n"
                                  + indent + f"    trace_rejections.append({value})\n"
                                  + lines[node.lineno - 1])
    for node in delegated:
        indent = " " * node.col_offset
        edits[node.lineno - 1] = (
            indent + "preparation = self._prepare_request_execution(batch_size, metadata)\n"
            + indent + "if preparation is None and trace_rejections is not None:\n"
            + indent + '    trace_rejections.append("request_layout_rejected")\n'
            + indent + "return preparation\n"
        )
    for index, output in edits.items():
        lines[index] = output
    source = "".join(lines)
    marker = "        is_graph_warmup: bool = False,\n    ) -> DecodeAclGraphPreparation | None:\n"
    return once(source, marker, marker.replace(
        "    ) ->", "        trace_rejections: list[str] | None = None,\n    ) ->",
    ))


def render(executor, runner, output):
    files = ((executor, EXECUTOR, prepare_executor), (runner, RUNNER, prepare_runner))
    output.mkdir()
    manifest = {}
    for path, expected, transform in files:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected PR #3011 source for {path.name}")
        revised = transform(raw.decode())
        compile(revised, path.name, "exec")
        (output / path.name).write_text(revised)
        manifest[path.name] = {"source_sha256": expected, "probe_sha256": sha256(revised.encode()).hexdigest()}
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executor", "runner", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.executor, args.runner, args.output), indent=2))
