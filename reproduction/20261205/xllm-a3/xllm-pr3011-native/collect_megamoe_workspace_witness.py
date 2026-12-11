"""Read sampled CANN scratch queries and terminal allocation witnesses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


KEYS = ('bytes','rows','hidden','topk','ep','experts','cap','max_recv','ccl_bytes','quant')
EVENT = re.compile(rb'TASK18_CANN_MEGAMOE_WORKSPACE event=(watermark|allocation_error) ' +
                   b' '.join(key.encode()+rb'=(\d+)' for key in KEYS))


def collect(run, exit_code):
    events = []
    failed_logs = {}
    for rank in range(16):
        path = run / f'rank-{rank}.log'
        if not path.is_file():
            continue
        raw = path.read_bytes()
        for kind, *values in EVENT.findall(raw):
            item = {'rank':rank,'event':kind.decode(),**dict(zip(KEYS,map(int,values)))}
            assert item['ep']==16 and item['experts']>0 and item['experts']%item['ep']==0
            events.append(item)
            if item['event']=='allocation_error':
                failed_logs[str(rank)]=sha256(raw).hexdigest()
    return {'scope':'Instrumented native MegaMoE WorkspaceSize and allocation. Diagnostic run.',
            'original_run_exit_code':exit_code, 'sampled_rank_count':len({row['rank'] for row in events}),
            'events':events,'failed_rank_log_sha256':failed_logs}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('exit_code',type=int)
    print(json.dumps(collect(**vars(parser.parse_args())),indent=2,allow_nan=False))
