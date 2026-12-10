"""Retain the selected cold128K service and hand it the exact direct-gather child."""

import argparse
from hashlib import sha256
from pathlib import Path


LAUNCHER = "9ad5bb29c5f4ac0c4aa7fd64c6a8a097a3e734136f2521a488ed3146b6dcc0bc"


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != LAUNCHER:
        raise ValueError("The known cold128K launcher changed")
    text = raw.decode()
    left = text.index("relative=packed-source/")
    right = text.index("bash -n arm/", left)
    text = text[:left] + '''python3 -B stage_direct_gather_cold128.py arm "$probe" >direct-gather-change.json
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)
''' + text[right:]
    changes = {
        '4d3b2c815e16ec4a65f768ce4ee3533455928fb4c34c2282ac7402592611ffde  $probe/candidate.py':
            '544e8e006378882a99d25db6458349cbd6947c68fe9eea11e8e441a4efa758bd  $probe/candidate.py',
        '    "50d7c9f37bfe9580cf2be64ad0b46d03b073764cc81a2fea08bfd8cc5b1842ed  $probe/probe-receipt.json" |':
            '    "705707231a0fd80cc0ccb4d9788e8f55fe8517a02f19554820c86341b55804ec  $probe/packed_page_direct_gather.py" |',
        "staging-cold128-packed-prefill-merge": "staging-cold128-packed-direct-gather",
        "waiting-for-ccl56-release": "waiting-for-cold64-plan-cache-release",
        '[[ $(cat "$preceding/queue.exit") =~ ^[0-9]+$ ]]':
            '[[ $(cat "$preceding/pacing.exit") == 0 && -s "$preceding/native-cold64.json" ]]',
        '[[ -z $(docker ps --filter "label=task18.run=task18-deepinfer-w8-ccl56-${preceding##*.}" --format \'{{.Names}}\') ]]':
            '''prior_run=$(realpath -e -- "$(cat "$preceding/arm/active-run.path")")
[[ -z $(docker ps --filter "name=task18-deepinfer285-${prior_run##*.}" --format '{{.Names}}') ]]''',
        "starting-primary-cold128-packed-prefill-merge": "starting-primary-cold128-packed-direct-gather",
        "*_merge_packed_pages*.npubin": "*_pack_pages_direct*.npubin",
        "primary-cold128-packed-prefill-merge-formal-and-quality-verified":
            "primary-cold128-packed-direct-gather-formal-and-quality-verified",
    }
    for before, after in changes.items():
        if text.count(before) != 1:
            raise ValueError(f"Unexpected cold128K runner anchor: {before[:70]}")
        text = text.replace(before, after, 1)
    text = text.replace("$preceding/queue.pid", "$preceding/pacing.pid").replace(
        "$preceding/queue.exit", "$preceding/pacing.exit",
    )
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
