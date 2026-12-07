"""Reuse static page indices or change the chunk size of the scored packed path."""

import argparse
from hashlib import sha256
from pathlib import Path

from prepare_deepinfer_packed_query_broadcast import REFERENCE


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one packed source anchor: {old.strip()}")
    return source.replace(old, new, 1)


def prepare(original, chunk_rows):
    if sha256(original).hexdigest() != REFERENCE:
        raise ValueError("Expected the attention source from the qualified packed run")
    source = replace_once(original.decode(), "_CHUNK_ROWS = 64", f"_CHUNK_ROWS = {chunk_rows}")
    source = replace_once(source, "    for start in range(0, rows, _CHUNK_ROWS):", """    page_capacity = min(rows, _CHUNK_ROWS) * pages_per_row
    page_index = torch.arange(page_capacity + 1, dtype=torch.int32, device=query.device)
    page_table = page_index[:-1].view(-1, 1)

    for start in range(0, rows, _CHUNK_ROWS):""")
    return replace_once(source, """        index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
        table = index[:page_count].view(-1, 1)""", """        index = page_index[:page_count + 1]
        table = page_table[:page_count]""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk-rows", choices=(64, 128, 256), type=int, required=True)
    args = parser.parse_args()
    code = prepare(args.original.read_bytes(), args.chunk_rows)
    compile(code, args.output.name, "exec")
    with args.output.open("x") as destination:
        destination.write(code)
    print(sha256(code.encode()).hexdigest())
