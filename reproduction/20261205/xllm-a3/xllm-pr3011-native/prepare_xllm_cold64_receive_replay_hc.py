"""Compose the archived replay-only HC tiling with the cold-64K receive experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_pr3011_hc_post_reuse import REPLAY_CALL, REPLAY_PRE, replace_once


INPUT_SHA = {
    "model": "b7260092b8aadd8584e408fb6182b47563825fe146dd48993d21f7925791b97d",
    "launcher": "8fae8cd8b7dfc8f201fbda5fbe97bc99a5bed97d9951193247a9d9d1fd4abeb9",
}


def model(source):
    marker = "    @staticmethod\n    def make_identity_pre_mix"
    replay = replace_once(REPLAY_PRE, "        output = x.new_empty", """        if not getattr(self, '_task18_replay_hc_tiling_seen', False):
            logger.info(f'TASK18_REPLAY_HC_TILING rows={x.size(0)} tile_rows={tile_rows}')
            self._task18_replay_hc_tiling_seen = True
        output = x.new_empty""")
    source = replace_once(source, marker, replay + marker)
    source = replace_once(source, REPLAY_CALL, REPLAY_CALL.replace("self.hc.hc_pre(", "self.hc.hc_pre_replay("))
    compile(source, "deepseek_v41.py", "exec")
    return source


def launcher(source):
    marker = "mv -- receive-model-binding.json.next receive-model-binding.json\n"
    return replace_once(source, marker, marker + """python3 -B prepare_xllm_cold64_receive_replay_hc.py model deepseek_v41.py >replay-hc-model-binding.json.next
mv -- replay-hc-model-binding.json.next replay-hc-model-binding.json
""")


def prepare(kind, source, output):
    before = source.read_bytes()
    original = sha256(before).hexdigest()
    if original != INPUT_SHA[kind]:
        raise ValueError(f"Unexpected {kind} preimage for the 24,576 receive arm")
    rendered = {"model": model, "launcher": launcher}[kind](before.decode()).encode()
    temporary = output.with_name(output.name + ".replay-hc-next")
    with temporary.open("xb") as file:
        file.write(rendered)
    temporary.replace(output)
    return {"kind": kind, "source_sha256": original, "candidate_sha256": sha256(rendered).hexdigest(),
            "replay_hc_tile_rows": 512}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=tuple(INPUT_SHA))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(prepare(args.kind, args.source, args.destination or args.source), indent=2))
