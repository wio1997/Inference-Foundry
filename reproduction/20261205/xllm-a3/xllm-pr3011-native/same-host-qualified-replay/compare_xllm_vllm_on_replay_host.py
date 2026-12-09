"""Compare the qualified xLLM replay profiles with one completed vLLM run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys

archive_tools = Path(__file__).resolve().parents[2]
if (archive_tools / 'compare_task18_four_tiers.py').is_file():
    sys.path.append(str(archive_tools))
from compare_task18_four_tiers import formal_metric, indexed, native_phase


LENGTHS = (32768, 65536, 131072, 262144)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def beneath(root, path):
    path = path.resolve(strict=True)
    path.relative_to(root)
    return path


def compare(work, reference_path, reference_sha, expected_host):
    if socket.gethostname().split('.')[0] != expected_host:
        raise ValueError("The replay and reference must be read on their benchmark host")
    work = work.resolve(strict=True)
    reference_path = beneath(work, reference_path)
    if digest(reference_path) != reference_sha or (work / 'vllm-reference.exit').read_text().strip() != '0':
        raise ValueError("The four-tier vLLM reference differs from the verified run")
    reference = read(reference_path)
    if reference['engine'] != 'vllm' or not reference['full4_verified']:
        raise ValueError("The comparison requires all four verified vLLM profiles")
    vllm_metrics = indexed(reference['formal_metrics'], ('input_tokens',))
    vllm_phases = indexed(reference['phase_checks'], ('input_tokens', 'phase'))
    runtime = beneath(work, Path((work / 'xllm-qualified-replay.path').read_text().strip()))
    result = []
    for length in LENGTHS:
        for phase, count in (('warmup', 16), ('formal', 32)):
            check = vllm_phases[length, phase]
            if ((check['successful'], check['max_concurrency'], check['output_tokens']) != (count, 16, 1024)
                    or not check['exact_actual_inputs_match_shared_dataset']
                    or check['steady_activity']['observed_activity']):
                raise ValueError(f"Invalid vLLM {phase} receipt at {length}")
        reference_metrics = formal_metric(vllm_metrics[length,], length)
        row = {'input_tokens': length, 'vllm': reference_metrics, 'vllm_duration_s': vllm_metrics[length,]['duration_s']}
        proof_path = runtime / f'replay-qualified-{length}.json'
        if proof_path.is_file():
            proof = read(proof_path)
            if (proof['input_tokens'], proof['rank_count']) != (length, 16):
                raise ValueError(f"Invalid xLLM rank/shape qualification at {length}")
            stage = beneath(runtime, Path((runtime / f'stage-{length}.path').read_text().strip()))
            run = beneath(runtime, Path((stage / 'run.path').read_text().strip()))
            for phase, count in (('warmup', 16), ('formal', 32)):
                receipt = run / 'aisbench' / f'{phase}_{length}_validated.json'
                if digest(receipt) != proof[phase]['evidence_sha256']:
                    raise ValueError(f"The xLLM {phase} receipt changed at {length}")
                observed = native_phase(receipt, phase, length, count, 'xllm')
            metrics = formal_metric(observed['aisbench'], length)
            score = 'aggregate_output_tokens_per_s'
            row.update(xllm=metrics, xllm_duration_s=observed['aisbench']['duration_s'],
                       xllm_replay_receipt_sha256=digest(proof_path),
                       fixed_answer_sha256=proof['fixed_answer_sha256'],
                       xllm_above_vllm=metrics[score] > reference_metrics[score])
            if 'kv_budget_bytes' in proof:
                row['xllm_recovered_kv_budget_bytes'] = proof['kv_budget_bytes']
        result.append(row)
    return {'reference_receipt_sha256': reference_sha, 'input_tokens_by_tier': list(LENGTHS),
            'qualified_xllm_tiers': sum('xllm' in row for row in result), 'tiers': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('reference_sha256')
    parser.add_argument('expected_host')
    args = parser.parse_args()
    print(json.dumps(compare(args.work, args.reference, args.reference_sha256, args.expected_host), indent=2))
