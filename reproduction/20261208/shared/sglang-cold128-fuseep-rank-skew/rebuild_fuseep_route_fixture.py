"""Form legal top-k rows from a recorded multiset of sends per physical expert."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from heapq import heapify, heappop, heappush
import json
from pathlib import Path


EXPERTS = 400
WORLD = 16
TOP_K = 6


def restore_histogram(histogram, active_rows):
    expected = dict(histogram)
    if len(histogram) != len(expected) or sum(expected.values()) != active_rows * TOP_K or any(
        not 0 <= expert < EXPERTS or not 0 < count <= active_rows for expert, count in expected.items()
    ):
        raise ValueError("Unrealizable top-k expert histogram")
    queue = [(-count, expert) for expert, count in expected.items()]
    heapify(queue)
    rows = []
    for _ in range(active_rows):
        if len(queue) < TOP_K:
            raise ValueError("Cannot complete a row with distinct experts")
        top = [heappop(queue) for _ in range(TOP_K)]
        rows.append([expert for _, expert in top])
        for remaining, expert in top:
            if remaining < -1:
                heappush(queue, (remaining + 1, expert))
    assert not queue
    assert Counter(expert for row in rows for expert in row) == expected
    return rows


def balanced_histogram(rank, active_rows):
    # Use a rotated contiguous section of a repeating 400-expert sequence. No
    # single top-k row can repeat an expert, including at the sequence seam.
    edges = (rank * 17 + edge for edge in range(active_rows * TOP_K))
    return sorted(Counter(edge % EXPERTS for edge in edges).items())


def fixture(directory, ordinal, layer):
    source_hashes = {}
    samples = []
    for rank in range(WORLD):
        path = directory / f"rank-{rank:02}.jsonl"
        raw = path.read_bytes()
        source_hashes[path.name] = sha256(raw).hexdigest()
        matches = (json.loads(line) for line in raw.splitlines())
        row, = (record for record in matches if (record["ordinal"], record["layer"]) == (ordinal, layer))
        assert row["rank"] == rank
        active, source = row["active_rows"], row["source_rows"]
        assert 0 <= active <= source
        # Keep counts compact for transport. Constructing each row in the
        # device harness gives both arms exactly the same legal top-k shape.
        for histogram in (row["sent_by_expert"], balanced_histogram(rank, active)):
            restore_histogram(histogram, active)
        samples.append({"rank": rank, "active_rows": active, "source_rows": source,
                        "global_tokens": row["global_tokens"], "capacity": row["capacity"],
                        "batch_tokens": row["batch_tokens"], "launch_ns": row["launch_ns"],
                        "histogram": row["sent_by_expert"]})

    batch_shapes = {tuple(row.pop("batch_tokens")) for row in samples}
    assert len(batch_shapes) == 1
    first_launch = min(row["launch_ns"] for row in samples)
    for row in samples:
        row["launch_offset_ns"] = row.pop("launch_ns") - first_launch
    return {"ordinal": ordinal, "layer": layer, "batch_tokens": list(batch_shapes.pop()),
            "source_rank_sha256": source_hashes, "ranks": samples,
            "scope": "Actual expert send counts and source geometry, with synthesized route ordering and hidden activations."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("ordinal", type=int)
    parser.add_argument("layer", type=int)
    args = parser.parse_args()
    print(json.dumps(fixture(args.directory.resolve(strict=True), args.ordinal, args.layer), indent=2))
