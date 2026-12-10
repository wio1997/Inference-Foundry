"""Check whether the cold-32K wall-time regression is localized to one tail."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def summarize(control, candidate, pair_path, formal, load_times):
    pair_bytes = pair_path.read_bytes()
    pair = json.loads(pair_bytes)
    old, old_sha = formal(control, load_times, 32768)
    new, new_sha = formal(candidate, load_times, 32768)
    assert (old_sha, new_sha) == (pair['control_accepted_sha256'], pair['candidate_accepted_sha256'])
    assert old.keys() == new.keys() and len(new) == 32
    first_wave = set(sorted(new, key=lambda k: new[k][0])[:16])
    origin = min(t[0] for t in new.values())
    ordered = sorted(new, key=lambda k: new[k][-1], reverse=True)
    deadline = pair['wall_seconds']['control']
    makers = {key for key in new if new[key][-1] - origin > deadline}

    def summary(key):
        points = new[key]
        old_points = old[key]
        baseline = old_points[-1] - old_points[1]
        actual = points[-1] - points[1]
        return {'request_sha256': key, 'first_wave': key in first_wave,
                'candidate_first_s': points[1] - origin, 'candidate_completion_s': points[-1] - origin,
                'candidate_post_first_s': actual, 'control_post_first_s': baseline,
                'paired_post_first_delta_s': actual - baseline}

    def replay(keys):
        return max((t[1] + old[k][-1] - old[k][1] if k in keys else t[-1]) for k, t in new.items()) - origin

    return {'scope': 'Candidate start and first token are fixed; replacement cases substitute the paired control post-first span without rescheduling other requests. This is a timing counterfactual.',
            'paired_receipt_sha256': sha256(pair_bytes).hexdigest(), 'control_wall_s': deadline,
            'candidate_wall_s': replay(set()), 'requests_ending_past_control_wall': len(makers),
            'top_five_tails': [summary(k) for k in ordered[:5]],
            'wall_after_replacing_single_latest_span_s': replay({ordered[0]}),
            'wall_after_replacing_three_latest_spans_s': replay(set(ordered[:3])),
            'wall_after_replacing_all_post_first_spans_s': replay(set(new))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('control', 'candidate', 'pair', 'formal_reader', 'timeline_reader'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.control, args.candidate, args.pair, run_path(str(args.formal_reader))['formal'],
                               run_path(str(args.timeline_reader))['load_times']), indent=2))
