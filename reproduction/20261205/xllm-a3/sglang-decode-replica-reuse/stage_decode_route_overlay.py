"""Apply the diagnostic taps to the pinned SGLang target-verify and FuseEP sources."""

import argparse
import hashlib
import json
from pathlib import Path


GRAPH_SHA = "7a2665a6976511651cb6dae997398b8954ca47f54cdd74b6b402fa2ff5d944f5"
FUSEEP_SHA = "b1ef33f54ccc5a10b69b31ece52c366a7efc26b658f6cffba129dd93240b9b1d"
IMPORT = "import task18_decode_route_capture as _task18_route_capture\n"


def change(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one source anchor: {before.strip()[:100]}")
    return source.replace(before, after, 1)


def graph_overlay(source):
    anchor = "from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode\n"
    source = change(source, anchor, IMPORT + anchor)
    anchor = "            def run_once():\n"
    source = change(
        source, anchor,
        "            task18_route_state = _task18_route_capture.new_capture(self, num_tokens)\n\n" + anchor,
    )
    forward = (
        "                    out = forward(\n"
        "                        forward_batch.input_ids,\n"
        "                        forward_batch.positions,\n"
        "                        forward_batch,\n"
        "                        **kwargs,\n"
        "                    )\n"
    )
    source = change(
        source, forward,
        "                    with _task18_route_capture.capture_scope(task18_route_state):\n"
        + "".join("    " + line for line in forward.splitlines(keepends=True)),
    )
    anchor = "    def _set_dp_real_num_tokens(self, raw_num_token: int) -> None:\n"
    source = change(
        source, anchor,
        "                _task18_route_capture.register(self, shape_key, task18_route_state)\n\n" + anchor,
    )
    anchor = "            output = self.backend.replay(self._replay_graph_key, forward_batch)\n"
    source = change(
        source, anchor,
        "            task18_route_started = _task18_route_capture.begin_replay(\n"
        "                self, self._replay_graph_key, forward_batch\n"
        "            )\n" + anchor,
    )
    anchor = "            output = self._process_output_after_replay(output, forward_batch)\n"
    return change(
        source, anchor, anchor
        + "            _task18_route_capture.publish(\n"
        + "                self, self._replay_graph_key, forward_batch, task18_route_started\n"
        + "            )\n",
    )


def fuseep_overlay(source):
    anchor = "def forward_fuseep_dsv41(layer, hidden_states, topk_output):\n"
    source = change(source, anchor, IMPORT + "\n\n" + anchor)
    anchor = "        torch.ops.sglang_dsv41_fused.dispatch(\n"
    return change(
        source, anchor, "        _task18_route_capture.collect(layer, ids, active, group)\n" + anchor,
    )


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "fuseep", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = {}
    for path, expected, patch in (
        (args.graph, GRAPH_SHA, graph_overlay), (args.fuseep, FUSEEP_SHA, fuseep_overlay),
    ):
        base = path.read_bytes()
        if digest(base) != expected:
            raise ValueError(f"Unexpected source for {path.name}")
        candidate = patch(base.decode()).encode()
        compile(candidate, path.name, "exec")
        results[path.name] = {"source_sha256": expected, "overlay_sha256": digest(candidate)}
        with (args.output / path.name).open("xb") as result:
            result.write(candidate)
    print(json.dumps(results, indent=2))
