"""Add opt-in route counters to the active xLLM target model executor."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE = "f9b23bf5a8cbe33e0ee3641a40b77bbfd1d616d9c7a5b477c819f90b5b9284a1"
LAUNCHER = "32cce0a0a1ccfbe815248859215b7d496b057f725c9e807b5686ba074636996f"


COUNTERS = '''
    def _record_task18_acl_route(self, route, input_ids, metadata, preparation=None):
        counts = self._task18_acl_routes
        phases = tuple(getattr(metadata, "dp_is_decode", ()))
        if metadata.is_prefill or metadata.is_chunked_prefill:
            phase = "prefill"
        elif phases and not all(phases):
            phase = "mixed"
        else:
            phase = "decode"
        key = (
            phase,
            route,
            input_ids.numel(),
            preparation.padded_batch_size if preparation is not None else None,
        )
        counts[key] = counts.get(key, 0) + 1
        self._task18_acl_steps += 1
        if phase != "prefill" and self._task18_acl_steps <= 4096:
            logger.info("TASK18 ACL target step=%d phase=%s route=%s rows=%d padded_rows=%s",
                        self._task18_acl_steps, *key)
        if self._task18_acl_steps == 1 or self._task18_acl_steps % 32 == 0:
            logger.info("TASK18 ACL target routes steps=%d counts=%s", self._task18_acl_steps, counts)

'''


def replace_once(text, original, candidate):
    if text.count(original) != 1:
        raise ValueError("Could not locate the checked target-executor anchor")
    return text.replace(original, candidate, 1)


def prepare(raw):
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Expected the xLLM executor used by the live QLI V3 profile")
    text = raw.decode()
    if "\nimport os\n" not in text:
        text = replace_once(text, "from __future__ import annotations\n",
                            "from __future__ import annotations\n\nimport os\n")
    marker = "        self._serving_acl_graph_logged = False\n"
    text = replace_once(text, marker, marker + '''
        task18_route_probe = os.environ.get("XLLM_TASK18_ACL_ROUTE_PROBE") == "1"
        self._task18_acl_routes = {} if task18_route_probe and type(self.model).__name__ == "DeepseekV41ForCausalLM" else None
        self._task18_acl_steps = 0
''')
    start = "    @torch.inference_mode()\n    def execute("
    text = replace_once(text, start, COUNTERS + start)
    active_graph = "                    if not is_graph_warmup and not self._serving_acl_graph_logged:\n"
    text = replace_once(text, active_graph, '''                    if self._task18_acl_routes is not None and not is_graph_warmup:
                        self._record_task18_acl_route("graph", input_ids, metadata, preparation)
''' + active_graph)
    active_eager = "        return self.eager_runner.execute(\n            input_ids,\n"
    text = replace_once(text, active_eager, '''        if self._task18_acl_routes is not None and not is_graph_warmup:
            route = "eager-no-runner" if graph_runner is None else "eager-rejected"
            self._record_task18_acl_route(route, input_ids, metadata)
''' + active_eager)
    compile(text, "executor.py", "exec")
    return text


def prepare_launcher(raw):
    if sha256(raw).hexdigest() != LAUNCHER:
        raise ValueError("Expected the verified xLLM QLI V3 profiling launcher")
    text = raw.decode()
    anchor = '        -e XLLM_V41_NATIVE_QLI_V3=1\n'
    return replace_once(text, anchor, anchor + """
        -e XLLM_TASK18_ACL_ROUTE_PROBE=1
        -v "$driver/executor-route-probe.py:$package/xllm/python/model_executor/executor.py:ro"
""")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--launcher", action="store_true")
    args = cli.parse_args()
    operation = prepare_launcher if args.launcher else prepare
    result = operation(args.source.read_bytes())
    with args.output.open("x") as stream:
        stream.write(result)
