"""Bind the alternative QLI page writer without changing candidate selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


REFERENCE = "1142674ea25bee82d40a89370f69ea12c34155b8d87de37ce2f7ec5bcaac4293"
FUSED_CUTOFF = "43ae56743b6f4f6dd572313a6590453df1540e7af0e3fb33c70ce58bd8f7c034"
SWITCH = "SGLANG_QLI_VIRTUAL_GATHER_PAGE_TABLE"
ORIGINAL = """    ordered = torch.arange(pages, dtype=torch.int32, device=device).expand(groups, pages)
    place = torch.where(bitmap != 0, ranks - 1, capacity)
    values = torch.zeros((groups, capacity + 1), dtype=torch.int32, device=device)
    values.scatter_(1, place.long(), ordered)
    logical = values[:, :capacity].contiguous()

    # Refactor [P,128,1,D] into [P*8,16,1,D] without rearranging storage.
    factor = SOURCE_PAGE_ROWS // PAGE_ROWS
    physical = block_table.reshape(-1)[logical.div(factor, rounding_mode="floor").long()] * factor
    physical = (physical + logical.remainder(factor)).int()
"""


def emit(path):
    source = path.read_bytes()
    assert sha256(source).hexdigest() in {REFERENCE, FUSED_CUTOFF}
    code = source.decode()
    if code.count(ORIGINAL) != 1:
        raise ValueError("The original QLI table preparation has changed")
    insert = f"""    tables = None
    if os.environ.get("{SWITCH}") == "1":
        from qli_gather_page_tables import gather_page_tables

        tables = gather_page_tables(ranks, block_table, capacity)
    if tables is None:
""" + "".join("    " + line if line.strip() else line for line in ORIGINAL.splitlines(keepends=True)) + (
        "    else:\n"
        "        logical, physical = tables\n"
    )
    emitted = code.replace(ORIGINAL, insert, 1)
    compile(emitted, str(path), "exec")
    return emitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    text = emit(args.source)
    args.destination.write_text(text)
    print(json.dumps({
        "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
        "emitted_sha256": sha256(text.encode()).hexdigest(),
        "switch": SWITCH,
    }, indent=2))
