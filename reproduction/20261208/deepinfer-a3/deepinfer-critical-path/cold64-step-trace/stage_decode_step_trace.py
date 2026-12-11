"""Attach the diagnostic to the exact DeepInfer cold-64K worker sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


WORKER = "worker/worker.py"
STATE = "worker/zos_status.py"
SAMPLER = "model_executor/layers/sampler.py"
DRAFT = "worker/dflash_cuda_graph_runner.py"
PINS = {
    WORKER: "ad32e595d9ab289dff1a7709136431ac60dae709e9e5123ae42eb0ebf7c30cbb",
    STATE: "2acfc184627812ffb23d6b7f1b55d2261e8ff006043488594208a7e88fce1b39",
    SAMPLER: "81205a12e860041ffa904321b852db2d048bc038bb07d494dbb78b44b522d9a9",
    DRAFT: "e98d48d305de788a68eb899e8ae9d621ccefe8cda107dfeefe0c4ded732dbfc3",
}


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one source anchor {old!r}")
    return text.replace(old, new, 1)


def wrap(text, start, end, header):
    section = text.index(start)
    stop = text.index(end, section)
    lines = text[section:stop].splitlines(keepends=True)
    indent = len(start) - len(start.lstrip())
    return text[:section] + " " * indent + header + "\n" + "".join(
        "    " + line if line.strip() else line for line in lines
    ) + text[stop:]


def worker(text):
    text = once(text, "from deepinfer.worker.base import WorkerBase\n",
                "from deepinfer.worker.base import WorkerBase\nimport task18_decode_step_trace as decode_trace\n")
    text = once(text, "        # 1. forward curr step\n", """        trace = decode_trace.begin(self.is_driver_worker and not is_prompt and not is_placeholder)
        # 1. forward curr step
""")
    text = once(text, '        input_metadata = main_model_output.input_metadata\n', """        if trace is not None:
            trace.forward_events = cuda_timer.latest_event_pair("device_forward")
        input_metadata = main_model_output.input_metadata
""")
    text = wrap(text, "        sampler_output = self.model_runner.execute_sample(\n", "\n        sample_events =",
                "with decode_trace.recording(trace):")
    text = once(text, '        with cpu_timer.record("pre_sampler_sync"):\n', """        if trace is not None:
            trace.sample_events = cuda_timer.latest_event_pair("device_sample")
        with cpu_timer.record("pre_sampler_sync"):
""")
    text = once(text, "            graph_size=graph_size,\n", "            graph_size=graph_size,\n            task18_decode_trace=trace,\n")
    return once(text, "                request_outputs = self.engine_callbacks.post_process_fn(step_state)\n", """                trace = step_state.task18_decode_trace
                batch_size = len(step_state.seq_metadata_list) if trace is not None else 0
                request_outputs = self.engine_callbacks.post_process_fn(step_state)
                if trace is not None:
                    from deepinfer._C.engine import RequestOutput
                    decode_trace.emit(trace, step_state.graph_size, batch_size, request_outputs,
                                      torch.distributed.get_rank(), RequestOutput)
""")


def sampler(text):
    text = once(text, "class Sampler(nn.Module):\n", "import task18_decode_step_trace as decode_trace\n\n\nclass Sampler(nn.Module):\n")
    text = wrap(text, "            (\n                sampled_tokens,\n", "\n            golden_tokens =",
                'with decode_trace.span("verification", torch.cuda.Event):')
    return wrap(text, "                predict_tokens = mtp_module.decode_forward(\n", "                if emitted_stop_token",
                'with decode_trace.span("draft_forward", torch.cuda.Event):')


def stage(source):
    tree = source / "deepinfer"
    observed = {name: sha256((tree / name).read_bytes()).hexdigest() for name in PINS}
    if observed != PINS:
        raise ValueError(f"Qualified source SHA mismatch: {observed}")
    current = {name: (tree / name).read_text() for name in PINS}
    current[WORKER] = worker(current[WORKER])
    current[STATE] = once(current[STATE], "    graph_size: int = 0\n",
                          "    graph_size: int = 0\n    task18_decode_trace: object | None = None\n")
    current[SAMPLER] = sampler(current[SAMPLER])
    current[DRAFT] = once(current[DRAFT], "        _, data = self.select(req_cnt)\n", """        bucket, data = self.select(req_cnt)
        from task18_decode_step_trace import draft_bucket
        draft_bucket(bucket)
""")
    for name, text in current.items():
        compile(text, name, "exec")
    for name, text in current.items():
        (tree / name).write_text(text)
    probe = Path(__file__).with_name("task18_decode_step_trace.py")
    shutil.copyfile(probe, source / probe.name)
    return {"qualified_sha256": observed, "patched_sha256": {name: sha256(text.encode()).hexdigest()
                                                               for name, text in current.items()},
            "probe_sha256": sha256(probe.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(stage(parser.parse_args().source), indent=2))
