"""Verify the selected image's slot-publishing and graph-padding boundaries."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


PINS = {
    "overlap_utils.py": "3a6eea2feba18d9c0cef5c9e133ffb178111fa9f81e92ef2a2ea6e406a929cfb",
    "scheduler.py": "9d9af1f7f818b70c074f8e610b1b21b46968eed60a5151d2742691da08204d04",
    "dspark_verify.py": "18795edab6982dc23c586dc0a8b01e5fd7f583603ab45eb19c3379f4f6d268b3",
    "dspark_worker_v2.py": "2e4c80195e0a779610711db005255c0732b8e166d77b85185a04d07138f6db71",
    "cuda_graph_buffer_registry.py": "285cc199d1ae8641f9205747ce00410c2661c454de1f27dc040c5d1c649ddb66",
}


def method(source, name):
    node, = (node for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(source, node)


def ordered(source, *markers):
    places = [source.index(marker) for marker in markers]
    assert places == sorted(places) and len(set(places)) == len(markers)


def audit(source_dir):
    code = {}
    for name, expected in PINS.items():
        raw = (source_dir / name).read_bytes()
        assert sha256(raw).hexdigest() == expected, name
        code[name] = raw.decode()
    future = code["overlap_utils.py"]
    publish = method(future, "publish")
    ordered(publish, "self.new_seq_lens_buf[indices] =", "self.publish_ready.record()",
            "self.task18_slot_readback.publish(task18_slot_keys)")
    resolve = method(future, "resolve_seq_lens_cpu")
    ordered(resolve, "self.publish_ready.wait()", "batch.seq_lens = self.new_seq_lens_buf[fi]",
            "tracked.read(batch, fi", "batch.seq_lens_cpu = batch.seq_lens.cpu()")
    assert future.count("self._adopt_relay(") == 1
    owner, = (n for n in ast.parse(future).body if isinstance(n, ast.ClassDef) and n.name == "FutureMap")
    init, = (n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert "self._adopt_relay(" in ast.get_source_segment(future, init)
    ordered(method(code["scheduler.py"], "run_batch"), "tracked_lengths.begin_forward(batch, future_indices)",
            "task18_slot_keys=keys", "batch_result = self.model_worker.forward_batch_generation(")
    ordered(method(code["dspark_verify.py"], "_scatter_future_relay"), "rows = req_pool_indices[:bs].to(torch.int64)",
            "self.future_relay.new_seq_lens[rows] =")
    ordered(method(code["dspark_worker_v2.py"], "_forward_decode"),
            "relay.published_seq_lens = accept.new_seq_lens", "on_publish(accept.new_seq_lens")
    registry = ast.parse(code["cuda_graph_buffer_registry.py"])
    slot, = (node for node in ast.walk(registry) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "GraphSlot" and node.args
             and isinstance(node.args[0], ast.Constant) and node.args[0].value == "req_pool_indices")
    padding, = (arg.value for arg in slot.keywords if arg.arg == "padding_policy")
    assert ast.unparse(padding) == "PaddingPolicy.ZERO"
    return {"scope": "Static source checks on mounted files of the cold 256K slot-copy image. Runtime branch coverage and measured outcomes are separate.",
            "source_sha256": PINS, "invalidates_active_slots_before_worker": True,
            "records_slot_event_after_native_publication": True, "retains_original_device_gather_wait": True,
            "adopts_graph_relay_only_during_init": True, "graph_scatter_uses_request_slot_indices": True,
            "graph_input_padding_is_slot_zero": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    print(json.dumps(audit(parser.parse_args().source_dir), indent=2, allow_nan=False))
