"""Lower only the xLLM eager MegaMoE dispatch cap on the pinned source."""

import argparse
from hashlib import sha256
from pathlib import Path


PARENT = '621532fa99dbc5cf139023361f55cc11d27b42319a2cd34b10dfb106872d282b'
OLD = 'capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 2048)'
NEW = 'capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 1024)'


def render(path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == PARENT
    source = raw.decode()
    assert source.count(OLD) == 1
    candidate = source.replace(OLD, NEW, 1)
    compile(candidate, path.name, 'exec')
    path.write_text(candidate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    render(parser.parse_args().source)
