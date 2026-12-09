"""Add opt-in host-side execution timestamps to the pinned Python executor."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


SOURCE_SHA = 'fa4d2d293fe7b4e24b6fe6532bddd971aad81bb4adf72b9c96f20c9fd9d158c4'
DECORATOR = '''def _trace_host_forward(func):
    from functools import wraps
    import os
    import time

    if os.environ.get("XLLM_TASK18_HOST_FORWARD_TRACE") != "1":
        return func
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") not in {"0", "4", "8", "12"}:
        return func

    @wraps(func)
    def traced(self, input_ids, positions, metadata, *args, **kwargs):
        is_prefill = metadata.is_prefill or metadata.is_chunked_prefill
        rows = input_ids.numel()
        mode = "prefill" if is_prefill else "decode"
        model = type(self.model).__name__
        begin = time.time_ns()
        try:
            return func(self, input_ids, positions, metadata, *args, **kwargs)
        finally:
            end = time.time_ns()
            logger.info("TASK18_HOST_FORWARD mode=%s model=%s rows=%d begin_ns=%d end_ns=%d",
                        mode, model, rows, begin, end)

    return traced


'''


def prepare(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected Python executor source')
    text = raw.decode()
    anchor = 'class ModelExecutor:\n'
    execution = '    @torch.inference_mode()\n    def execute(\n'
    if text.count(anchor) != 1 or text.count(execution) != 1:
        raise ValueError('The host forward entry point changed')
    updated = text.replace(anchor, DECORATOR + anchor, 1)
    updated = updated.replace(execution, '    @_trace_host_forward\n' + execution, 1)
    compile(updated, str(output), 'exec')
    with output.open('x') as stream:
        stream.write(updated)
    return {'source_sha256': SOURCE_SHA, 'candidate_sha256': sha256(updated.encode()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))
