"""Check Cube and Vector instruction timers in the recorded native511 step."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


TIMERS = ("Duration(us)", "Wait Time(us)", "aicore_time(us)", "aic_mac_time(us)",
          "aic_scalar_time(us)", "aic_mte1_time(us)", "aic_mte2_time(us)", "aic_fixpipe_time(us)",
          "aiv_time(us)", "aiv_vec_time(us)", "aiv_scalar_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)")


def audit(shape_file, csv_file):
    shape_raw = shape_file.read_bytes()
    shape = json.loads(shape_raw)
    assert sha256(csv_file.read_bytes()).hexdigest() == shape["kernel_details_sha256"]
    assert shape["capture"]["following_native_step"] == 511
    with csv_file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {32: [], 2048: []}
    for sample in shape["dispatch_records"]:
        row = rows[sample["kernel_csv_line"] - 2]
        assert row["Name"] == "DispatchFFNCombine"
        assert row["Input Shapes"].strip('"').split(";") == sample["input_geometry"]
        timers = {name: float(row[name]) for name in TIMERS}
        assert abs(timers["Duration(us)"] - sample["duration_ms"] * 1000) < 0.01
        reported = float(row["cube_utilization(%)"])
        calculated = 100 * timers["aicore_time(us)"] / timers["Duration(us)"]
        assert abs(reported - calculated) < 0.002
        groups[sample["input_rows"]].append({"kernel_csv_line": sample["kernel_csv_line"], **timers,
                                              "cube_utilization(%)": reported,
                                              "mac_to_wall_pct": 100 * timers["aic_mac_time(us)"] / timers["Duration(us)"]})
    baseline = {}
    for num_rows, samples in groups.items():
        assert len(samples) == 20
        fields = tuple(name for name in samples[0] if name != "kernel_csv_line")
        baseline[str(num_rows)] = {"samples": len(samples),
                                   "median": {key: median(x[key] for x in samples) for key in fields},
                                   "longest": max(samples, key=lambda x: x["Duration(us)"]),
                                   "shortest": min(samples, key=lambda x: x["Duration(us)"])}
    return {"device": shape["capture"]["rank"], "native_step": 511,
            "dispatch_shapes_sha256": sha256(shape_raw).hexdigest(),
            "kernel_details_sha256": shape["kernel_details_sha256"], "shapes": baseline,
            "scope": "A single rank and step. Cube utilization equals AIC span divided by task duration on all matched rows. The Cube instruction timer is reported separately. Core and instruction timers can overlap and do not independently attribute waiting."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape_file", type=Path)
    parser.add_argument("kernel_csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.shape_file, args.kernel_csv), indent=2, allow_nan=False))
