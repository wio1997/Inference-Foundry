"""Mark the earliest first-wave stream to observe subsequent local Prefill."""

import argparse
from pathlib import Path
from runpy import run_path
import json


ACCEPTED = "1c0b94fea90850c2881669a1b9c16b5d171eba4333182b6bbb90fcd1950598cb"


def select(accepted, formal_reader, timeline_reader, interval_tools):
    formal=run_path(str(formal_reader))["formal"]
    load_times=run_path(str(timeline_reader))["load_times"]
    streams,pin=formal(accepted,load_times,65536)
    assert pin==ACCEPTED and len(streams)==32
    initial=sorted(streams,key=lambda key:(streams[key][0],key))[:16]
    target=min(initial,key=lambda key:(streams[key][1],key))
    origin=min(r[0] for r in streams.values())
    gaps=run_path(str(interval_tools))["mixed_gaps"](streams,target)
    left,right,_,_=gaps[0]
    return {
        "scope":"Earliest initial-wave first token in the pinned cold64 formal control. This improves the opportunity to observe subsequent local Prefill while the same DP is decoding.",
        "target_request_id":"cold64-active-prefill-first-stream-01",
        "input_sha256":target,"input_tokens":65536,"target_is_in_initial_wave":True,
        "measurement_receipt_sha256":pin,"first_token_s":streams[target][1]-origin,
        "last_first_wave_token_s":max(streams[k][1] for k in initial)-origin,
        "target_end_s":streams[target][-1]-origin,
        "gap_total_seconds":right-left,"gap_from_client_start":left-origin,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("accepted","formal_reader","timeline_reader","interval_tools"):
        parser.add_argument(name,type=Path)
    print(json.dumps(select(**vars(parser.parse_args())),indent=2))
