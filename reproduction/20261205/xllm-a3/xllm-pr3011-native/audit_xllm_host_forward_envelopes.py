"""Join host forward call envelopes with the same run's scheduler selection gaps."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


FORWARD = re.compile(r'TASK18_HOST_FORWARD mode=(prefill|decode) model=(\w+) rows=(\d+) begin_ns=(\d+) end_ns=(\d+)')


def covered(intervals):
    total = 0.0
    right = float('-inf')
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def summarize(run, selection):
    raw = selection.read_bytes()
    trace = json.loads(raw)
    source = (run / 'aisbench/warmup_32768_validated.json').read_bytes()
    if trace['phase'] != 'warmup' or trace['qualification_sha256'] != sha256(source).hexdigest():
        raise ValueError('The selection and forward observations require one accepted warmup window')
    receipt = json.loads(source)
    origin = receipt['timing']['SQLite_first_request_wall']
    phase_end = receipt['timing']['SQLite_last_request_wall'] - origin
    events = sorted(s['at_s'] for req in trace['requests'] for s in req['prefill_selections'])
    starts, ends = [events[0]], []
    for left, right in zip(events, events[1:]):
        if right - left > .01:
            ends.append(left)
            starts.append(right)
    longest = sorted(zip(ends, starts[1:]), key=lambda span: span[1] - span[0], reverse=True)[:3]
    groups = []
    series = {}
    for rank in (0, 4, 8, 12):
        log = (run / f'rank-{rank}.log').read_bytes()
        intervals = []
        for mode, model, rows, begin, end in FORWARD.findall(log.decode(errors='replace')):
            start = int(begin) / 1e9 - origin
            finish = int(end) / 1e9 - origin
            if finish < start:
                raise ValueError(f'Reversed executor timestamp on rank {rank}')
            if start < phase_end and finish > 0:
                intervals.append((mode, model, int(rows), start, finish))
        if not intervals:
            raise ValueError(f'Missing serving-mode host forward events for rank {rank}')
        series[rank] = intervals
        gaps = []
        for start, end in longest:
            matched = defaultdict(list)
            for mode, model, rows, begin, finish in intervals:
                left, right = max(start, begin), min(end, finish)
                if right > left:
                    matched[(mode, model)].append((left, right, rows))
            gaps.append({'host_envelope_overlap_s': covered([(a, b) for v in matched.values() for a, b, _ in v]),
                         'by_mode_model': [{'mode': mode, 'model': model, 'calls_overlapping': len(v),
                                            'overlap_s': covered([(a, b) for a, b, _ in v]),
                                            'row_counts': sorted({n for _, _, n in v})}
                                           for (mode, model), v in sorted(matched.items())]})
        groups.append({'rank': rank, 'phase_forward_events': len(intervals),
                       'rank_log_sha256': sha256(log).hexdigest(), 'gaps': gaps})
    result = {'scope': 'Host call times in one xLLM execution. Device work may be asynchronous.',
              'selection_trace_sha256': sha256(raw).hexdigest(),
              'warmup_receipt_sha256': sha256(source).hexdigest(),
              'selection_groups': len(starts),
              'longest_gaps': [{'start_s': a, 'end_s': b, 'gap_s': b-a} for a, b in longest],
              'attention_group_leaders': groups}
    signature = [tuple(row[:2] for row in intervals) for intervals in series.values()]
    if all(seq == signature[0] for seq in signature):
        joined = []
        for start, end in longest:
            ordinals = sorted({i for intervals in series.values() for i, row in enumerate(intervals)
                               if row[3] < end and row[4] > start})
            aligned = []
            for i in ordinals:
                mode, model = signature[0][i]
                aligned.append({'ordinal_from_phase_start': i, 'mode': mode, 'model': model,
                                'ranks': [{'rank': rank, 'rows': spans[i][2], 'start_s': spans[i][3], 'end_s': spans[i][4]}
                                          for rank, spans in series.items()]})
            joined.append(aligned)
        result['calls_aligned_by_mode_model_order'] = joined
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('selection', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.selection), indent=2))
