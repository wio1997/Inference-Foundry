"""Explain which allocator specializations invalidated cold 128K score windows."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


KERNEL = "alloc_extend_kernel"
CACHE_SUFFIXES = {".json", ".npubin", ".source", ".ttadapter", ".ttir"}
BS_RANGE = re.compile(r"%load_offset = tt.make_range \{end = (\d+) : i32, start = 0 : i32\}")
LAST_LOC = re.compile(r"%last_loc_ptr: !tt.ptr<(i32|i64)>")


def audit(stage):
    result, = (stage / "runtime/results/sglang").glob("*_sglang")
    flagged = result / "compile_flagged_attempts"
    attempts = []
    for summary in sorted(flagged.glob("formal_131072_try*/*_steady_activity.json")):
        raw = summary.read_bytes()
        activity = json.loads(raw)
        assert activity["observed_activity"] and not (activity["modified_files"] or activity["removed_files"])
        groups = defaultdict(list)
        for name in activity["new_files"]:
            path = Path(name)
            assert not path.is_absolute() and ".." not in path.parts
            groups[path.parent].append(path)
        variants = []
        for directory, files in sorted(groups.items()):
            if not any(f.name == f"{KERNEL}.ttir" for f in files):
                continue
            assert {f.name.removeprefix("__grp__").removeprefix(KERNEL) for f in files} == CACHE_SUFFIXES
            assert len(files) == len(CACHE_SUFFIXES) + 1
            prefix = stage / "runtime" / directory
            ir = (prefix / f"{KERNEL}.ttir").read_text()
            bs, = BS_RANGE.findall(ir)
            loc, = LAST_LOC.findall(ir)
            meta = json.loads((prefix / f"{KERNEL}.json").read_bytes())
            assert meta["name"] == KERNEL
            variants.append({"cache_key": directory.name, "ttir_prefix_load_bound": int(bs),
                             "last_location_pointer_type": loc, "artifact_count": len(files),
                             "compiler_hash": meta["hash"],
                             "artifact_sha256": {name.name: sha256((stage / "runtime" / name).read_bytes()).hexdigest()
                                                 for name in sorted(files)}})
        attempts.append({"attempt": summary.parent.name, "steady_activity_sha256": sha256(raw).hexdigest(),
                         "total_new_objects": len(activity["new_files"]), "allocator_variants": variants})
    return {"scope": "Retained discarded formal windows. Kernel metadata and TTIR compare compiled specialization geometry only.",
            "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.stage.resolve(strict=True)), indent=2, allow_nan=False))
