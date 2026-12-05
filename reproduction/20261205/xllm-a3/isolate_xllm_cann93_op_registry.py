#!/usr/bin/env python3
"""Remove the incompatible FLA CausalConv1d metadata in an xLLM build container."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys


def isolate(report_path):
    info = find_spec('fla_npu')
    report = {'operator': 'CausalConv1d', 'scope': 'Build container A3 compiler metadata'}
    if info is not None and info.origin is not None:
        path = (Path(info.origin).parent / 'opp/vendors/fla_npu_transformer/op_impl/ai_core/tbe/config'
                / 'ascend910_93/aic-ascend910_93-ops-info.json')
        if path.is_file():
            original = path.read_bytes()
            registry = json.loads(original)
            duplicate = registry.get('CausalConv1d')
            if duplicate is not None:
                inputs = sum(re.fullmatch(r'input\d+', key) is not None for key in duplicate)
                if inputs != 12:
                    raise ValueError(f'Unexpected FLA CausalConv1d declaration with {inputs} inputs')
                del registry['CausalConv1d']
                updated = (json.dumps(registry, ensure_ascii=False, indent=2) + '\n').encode()
                pending = path.with_suffix('.build.next')
                pending.write_bytes(updated)
                pending.chmod(path.stat().st_mode & 0o777)
                pending.replace(path)
                report.update(removed_inputs=inputs, original_sha256=sha256(original).hexdigest(),
                              isolated_sha256=sha256(updated).hexdigest(), remaining_op_definitions=len(registry))
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    isolate(Path(sys.argv[1]))
