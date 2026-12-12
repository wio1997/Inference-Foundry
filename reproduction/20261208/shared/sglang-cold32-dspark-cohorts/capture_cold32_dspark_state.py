"""Capture the native DSpark counters after the frozen benchmark."""

from hashlib import sha256
import json
from urllib.request import ProxyHandler, build_opener


opener = build_opener(ProxyHandler({}))
with opener.open("http://127.0.0.1:18167/server_info", timeout=90) as response:
    payload = json.load(response)
recorders = [state["dspark_info_record"] for state in payload["internal_states"]]
assert len(recorders) == 4 and all(r["simulate_acc_len"] <= 0 for r in recorders)
assert all({"core", "reqs", "step_cpu_time"} <= set(rec["components"]) for rec in recorders)
records = []
for dp, recorder in enumerate(recorders):
    for row in recorder["records"]:
        for req in row.get("reqs") or ():
            if req.get("rid"):
                records.append({"dp": dp, "forward_ct": row["forward_ct"], "step_cpu_ms": row.get("step_cpu_ms"),
                                "rid_sha256": sha256(req["rid"].encode()).hexdigest(),
                                "prefix_len": req["prefix_len"], "verify_len": req["verify_len"],
                                "acc_len": req["acc_len"], "correct_drafts": req["correct_drafts"]})
print(json.dumps({"dp_recorders": len(recorders), "native_rows": records}, separators=(",", ":")))
