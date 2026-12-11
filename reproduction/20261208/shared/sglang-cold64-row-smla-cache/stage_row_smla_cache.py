"""Reuse read-only sparse-attention plans on the qualified 8192-row recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
from textwrap import indent

from stage_wide48_cap_matched_control import stage as materialize


SOURCE = Path("runtime/continuation_G86_prefill_query_exchange_20261115/candidate/smla_query_parallel.py")
PIN = "5b016e56182842dd168827fcab02563bdb4fe998f29ef134814d60297f72f31e"
BASELINE = "f34ae04a2653afbee4ed17b28b94c766b62bab4aa764394eccb7edba39d6907f"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
FLAG = "SGLANG_TASK18_ROW_SMLA_PLAN_CACHE"

CACHE = '''

def task18_cached_row_plan(backend, bindings, device, stream, local_end, ratios, build):
    state = getattr(backend, '_task18_row_sparse_plans', None)
    if state is None or state[:2] != (device, stream) or state[2] is not bindings:
        state = (device, stream, bindings, {})
        backend._task18_row_sparse_plans = state
    plans = state[3]
    key = (local_end, ratios)
    if key not in plans:
        plan = build()
        if len(plans) == 64:
            plans.pop(next(iter(plans)))
        plans[key] = plan
    else:
        hits = getattr(backend, '_task18_row_sparse_plan_hits', 0) + 1
        backend._task18_row_sparse_plan_hits = hits
        if hits == 1 or hits % 128 == 0:
            from time import time_ns
            from sglang.srt.runtime_context import get_parallel
            print(f'TASK18_ROW_SMLA_PLAN_HIT rank={get_parallel().tp_rank} hits={hits} '
                  f'local_end={local_end} wall_ns={time_ns()}', flush=True)
    return plans[key]
'''


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def render(source):
    assert sha256(source).hexdigest() == PIN
    code = source.decode()
    begin = '    cu = torch.tensor([0, 2048], dtype=torch.int32, device=device)\n'
    end = '    return dict(plans=plans, rank=rank, end=end, local_end=local_end,\n'
    assert code.count(begin) == code.count(end) == 1
    start, stop = code.index(begin), code.index(end)
    new = ('    def build_plans():\n' + indent(code[start:stop], '    ') + '        return plans\n\n'
           f"    if os.environ.get('{FLAG}') == '1':\n"
           '        stream = torch.npu.current_stream(device)\n'
           '        plans = task18_cached_row_plan(backend, bindings, device, stream, local_end, tuple(RATIOS), build_plans)\n'
           '    else:\n'
           '        plans = build_plans()\n')
    code = code[:start] + new + code[stop:]
    marker = '\nclass Workspace:'
    assert code.count(marker) == 1
    code = code.replace(marker, CACHE + '\nclass Workspace:', 1)
    compile(code, SOURCE.name, "exec")
    return code


def stage(root, archive, datasets, model, wide_run, control):
    assert (control / "formal.exit").read_text().strip() == "0"
    assert digest(control / "fixed-answer-65536.json") == QUALITY
    receipt, = control.glob("runtime/results/sglang/*/accepted_phases.json")
    assert digest(receipt) == BASELINE
    common = materialize(root, archive, datasets, model, wide_run)
    candidate = root / common["narrow_stage"]
    path = candidate / SOURCE
    assert not path.is_symlink() and path.resolve().is_relative_to(candidate)
    path.write_text(render(path.read_bytes()))
    launch = candidate / 'launch.sh'
    args = shlex.split(launch.read_text())
    original = shlex.split((control / 'launch.sh').read_text())
    assert args[-1] == original[-1]
    assert all(not arg.startswith(FLAG+'=') for arg in args + original)
    insertion = args.index('--entrypoint')
    args[insertion:insertion] = ['-e', FLAG+'=1']
    launch.write_text(shlex.join(args) + '\n')
    review = candidate / 'launch-review.json'
    review_doc = json.loads(review.read_bytes())
    review_doc['formal_launch_sha256'] = digest(launch)
    review.write_text(json.dumps(review_doc, indent=2) + '\n')
    runner = candidate / 'run_sglang_a3_tail_formal.sh'
    source = runner.read_text()
    anchor = 'python3 -B "$recipe/check_ready.py" --engine sglang --container "$name" >ready.json\n'
    assert source.count(anchor) == 1
    runtime_path = SOURCE.relative_to('runtime').as_posix()
    source_guard = (f'docker exec "$name" sha256sum /task/{runtime_path} >smla-plan-source.sha256\n'
                    f'[[ $(cut -d\' \' -f1 smla-plan-source.sha256) == {digest(path)} ]]\n')
    runner.write_text(source.replace(anchor, anchor + source_guard, 1))
    manifest = candidate / 'inputs.sha256'
    entries = {name.strip(): val for val,name in
               (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    for f in (launch, review, path, runner):
        entries[f.relative_to(candidate).as_posix()] = digest(f)
    manifest.write_text(''.join(f'{entries[name]}  {name}\n' for name in sorted(entries)))
    for script in (launch, runner):
        subprocess.run(['bash','-n', str(script)], check=True)
    subprocess.run(['sha256sum','--check','--strict','--quiet',manifest.name], cwd=candidate, check=True)
    proof = {'candidate': common['narrow_stage'], 'candidate_launch_sha256':digest(launch),
             'candidate_manifest_sha256':digest(manifest), 'reference_accepted_sha256':BASELINE,
             'reference_launch_sha256':digest(control/'launch.sh'),
             'source_parent_sha256':PIN,'source_candidate_sha256':digest(path), 'kv_tokens_per_dp':800000,
             'prefill_width':8192, 'flag':FLAG}
    (root/'row-smla-plan-pair.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','archive','datasets','model','wide_run','control'):
        parser.add_argument(name,type=Path)
    print(json.dumps(stage(**{name:path.resolve(strict=True) for name,path in vars(parser.parse_args()).items()}),indent=2))
