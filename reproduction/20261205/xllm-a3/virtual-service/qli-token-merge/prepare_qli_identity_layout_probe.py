"""Separate QLI tie ordering effects from removal of virtual pages."""

import argparse
from hashlib import sha256
from pathlib import Path


BLOCK = """
    # These controls leave every logical key ordinal in its original tile.
    group_ends = torch.arange(end - rows + GROUP_ROWS, end + 1, GROUP_ROWS, dtype=torch.int32, device=q.device)
    group_count = group_ends.numel()
    full_pages = table.expand(group_count, -1).contiguous()
    units = SOURCE_PAGE_ROWS // PAGE_ROWS
    subtables = (table.unsqueeze(-1) * units + torch.arange(units, dtype=torch.int32, device=q.device))
    full_virtual_pages = subtables.reshape(1, -1).expand(group_count, -1).contiguous()
    identity_meta = metadata(state.cu_query, group_ends, GROUP_ROWS, end)
    dense_reference = baseline_indices.sort(dim=-1).values
    def matching_rows(result):
        return int((result.sort(dim=-1).values == dense_reference).all(dim=-1).sum().cpu())
    split_only = score(k, ks, full_pages, candidate, state.cu_query, group_ends, GROUP_ROWS, identity_meta)[0]
    split_and_repage = score(k_virtual, ks_virtual, full_virtual_pages, candidate, state.cu_query,
                            group_ends, GROUP_ROWS, identity_meta)[0]
    output["tie_same_sets_per_row"] = {
        "query_split_only": matching_rows(split_only),
        "query_split_and_identity_16_token_pages": matching_rows(split_and_repage),
        "query_split_and_compacted_pages": set_count,
    }
    print(json.dumps(output),flush=True)
"""


def prepare(tied_probe, output):
    raw = tied_probe.read_bytes()
    if sha256(raw).hexdigest() != "e86fab0d8c38abed10df609cdd873966cc08a1c924fd04b31abed94215cd66ff":
        raise ValueError("Expected the measured exact-tie fixture")
    script = raw.decode()
    old = '    print(json.dumps(output),flush=True)\n\n    def device_time(fn):'
    if script.count(old) != 1:
        raise ValueError("Cannot locate the device evidence assembly")
    script = script[:script.index(old)] + BLOCK + script[script.index('if __name__ == "__main__":'):]
    compile(script, str(output), "exec")
    output.write_text(script)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tied_probe", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.tied_probe, args.output)
