"""Tie the tail-route dependencies to each current formal control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex


PINS={
    32768:"0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c",
    65536:"1c0b94fea90850c2881669a1b9c16b5d171eba4333182b6bbb90fcd1950598cb",
    131072:"b6ecccedc7dda2e70628c3e1c647a1dc793c19ab4312241af4c67cc4b71e748c",
    262144:"1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8",
}
SWITCHES=("SGLANG_DSV41_ROUTED_MEGA_MOE","SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY",
          "SGLANG_NPU_MHC_ROW_SHARD","SGLANG_NPU_FUSEEP_OWNER_COUNTS","SGLANG_NPU_USE_MULTI_STREAM")
MODULES=("deepseek_v4.py","fuseep_dsv41.py","sglang_mega_moe_routed.py")
ROUTED_COLD64_SHA="42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def ready_ranks(log, marker):
    return sorted({int(i) for i in re.findall(marker+rb" rank=(\d+)",log)})


def audit(stage,length):
    assert (stage/"formal.exit").read_text().strip()=="0"
    phase,=(stage/"runtime/results/sglang").glob("*/accepted_phases.json")
    pin=digest(phase)
    assert pin==PINS[length], (length,pin)
    obj=json.loads(phase.read_bytes())
    row,=(m for m in obj["formal_metrics"] if m["input_tokens"]==length)
    check,=(h for h in obj["phase_checks"] if h["input_tokens"]==length and h["phase"]=="formal")
    assert (check["successful"],check["output_tokens"],check["max_concurrency"])==(32,1024,16)
    assert check["exact_actual_inputs_match_shared_dataset"] and not check["steady_activity"]["observed_activity"]

    launcher=stage/"launch.sh"
    args=shlex.split(launcher.read_text())
    command=shlex.split(args[-1])
    env={}
    mounts={}
    for i,arg in enumerate(args):
        if i==0:
            continue
        if args[i-1]=="-e":
            k,_,v=arg.partition("=")
            if k in SWITCHES:
                env[k]=v
        if args[i-1]=="-v":
            host,dest,*_=arg.split(":")
            base=Path(dest).name
            if base in MODULES:
                assert base not in mounts
                mounts[base]=digest(Path(host))
    log_file=stage/"runtime/baseline/sglang/server.log"
    raw=log_file.read_bytes()
    graph_ready=ready_ranks(raw,b"TASK18_SGLANG_MEGA_MOE_READY")
    hcr=ready_ranks(raw,b"A3_V41_HC_ROW_SHARD")
    return {
        "input_tokens":length,"accepted_phases_sha256":pin,"launch_sha256":digest(launcher),
        "server_log_sha256":sha256(raw).hexdigest(),
        "output_tps":row["aggregate_output_tokens_per_s"],
        "bounded_replay_enabled_in_args":"--enable-decoder-swa-bounded-replay" in command,
        "launch_switches":env,"mounted_module_sha256":mounts,
        "routed_native_startup_ranks":graph_ready,"hc_row_shard_reported_ranks":hcr,
        "same_initialized_routed_provider_as_cold64":(env.get(SWITCHES[0])=="1"
             and mounts.get(MODULES[2])==ROUTED_COLD64_SHA and graph_ready==list(range(16))),
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",nargs=4,type=Path)
    stages=cli.parse_args().stage
    print(json.dumps({
        "scope":"Pinned full formal controls only. A loaded provider does not establish a replay-tail speedup or available capacity at another sequence length.",
        "profiles":[audit(path,len_) for path,len_ in zip(stages,sorted(PINS))],
    },indent=2))
