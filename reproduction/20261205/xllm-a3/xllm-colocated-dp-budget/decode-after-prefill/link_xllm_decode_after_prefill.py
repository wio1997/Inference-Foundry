"""Replace only PrefillFirstPolicy in the measured xLLM ACL engine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from build_xllm_scheduler_overlay import ARCHIVE, command, digest, replace_option
from link_grouped_qli import link


BASELINE_ENGINE = "9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc"
ANCESTOR = "78c607eae8a2fbba5ca1cbe3e933896840e42077cce4dca1af73ca54e9a9ae3c"
BASELINE_ARCHIVE = "7a3163b16c37fbb0a65e6010f7aec3bf1e308c1368b673ca14689078d522808c"
BASELINE_SOURCE = "7257b118e3b1c178a79fa5b239b4bad6ce98aeb72dc9d021f020bc18c82c2ca3"
CANDIDATE_SOURCE = "4cdd711ff79b89f931cdadd0b000fe0eccee6f51bd5579b863e8670dfd38c390"
POLICY_OBJECT = Path("xllm/core/scheduler/CMakeFiles/scheduler.dir/prefill_first_policy.cpp.o")


def build_candidate(build, target, source, previous, output):
    archive = previous / ARCHIVE.name
    original = (build / ARCHIVE).resolve(strict=True)
    if digest(previous / "xllm") != BASELINE_ENGINE or digest(archive) != BASELINE_ARCHIVE:
        raise ValueError("Expected the measured ACL scheduler and executable")
    candidate = output / "prefill_first_policy.cpp"
    if digest(target) != ANCESTOR or digest(source) != BASELINE_SOURCE or digest(candidate) != CANDIDATE_SOURCE:
        raise ValueError("The selected compiler inputs do not match the pinned policy")

    baseline = output / "baseline-xllm"
    link(build, target, {original: archive}, baseline)
    if digest(baseline) != BASELINE_ENGINE:
        raise ValueError("The original link could not reproduce the measured engine")

    obj = output / POLICY_OBJECT.name
    args = command(build, POLICY_OBJECT)
    index, = [i for i, value in enumerate(args) if value == str(source)]
    args[index] = str(candidate)
    replace_option(args, "-o", obj)
    if "-MF" in args:
        replace_option(args, "-MF", obj.with_suffix(".o.d"))
    subprocess.run(args, cwd=build, check=True)

    changed = output / ARCHIVE.name
    members = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    assert members.count(POLICY_OBJECT.name) == 1
    shutil.copyfile(archive, changed)
    subprocess.run(["ar", "rcs", changed, obj], check=True)
    assert subprocess.check_output(["ar", "t", changed], text=True).splitlines() == members
    for name in members:
        if name != obj.name:
            a = subprocess.check_output(["ar", "p", archive, name])
            b = subprocess.check_output(["ar", "p", changed, name])
            assert sha256(a).digest() == sha256(b).digest(), name

    engine = output / "xllm"
    link(build, target, {original: changed}, engine)
    data = subprocess.check_output(["readelf", "-d", str(engine)], text=True)
    assert "$ORIGIN" in data and r"\$ORIGIN" not in data
    subprocess.run(["grep", "-aFq", "Colocated exclusive Decode opportunity after Prefill", engine], check=True)
    return {"baseline_engine_sha256": BASELINE_ENGINE, "candidate_engine_sha256": digest(engine),
            "source_sha256": CANDIDATE_SOURCE, "replacement_object_sha256": digest(obj),
            "scheduler_archive_sha256": digest(changed), "other_archive_members_verified_unchanged": len(members) - 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("build", "target", "source", "previous", "output"):
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    print(json.dumps(build_candidate(args.build, args.target, args.source, args.previous, args.output), indent=2))
