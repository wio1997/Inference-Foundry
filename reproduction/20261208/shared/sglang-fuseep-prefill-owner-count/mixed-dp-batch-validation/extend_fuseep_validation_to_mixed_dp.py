"""Extend the verified batch guard to one Prefill DP with Decode on peers."""

import argparse
from hashlib import sha256
from pathlib import Path

BASE_WRAPPER = "7a65bfe814996e5012f87b3a7ce0fe2f1bd54d31efe00936d7583316083917f0"

BUDGET = '''# One DP has four EP source ranks. Each source is bounded independently.
_PREFILL_SOURCE_ROWS = 2048
_DECODE_MAX_PADDED_ROWS = 128
_ROUTES_PER_ROW = 6


def prefill_receive_limit(dp_rows, is_extend):
    if (not is_extend or dp_rows is None or len(dp_rows) != 4
            or any(type(rows) is not int or rows < 0 for rows in dp_rows)
            or sum(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows) != 1):
        return None
    return 4 * _ROUTES_PER_ROW * sum(min(rows, _PREFILL_SOURCE_ROWS) for rows in dp_rows)
'''


def bind(source):
    def insert(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected base source at {old[:72]}")
        source = source.replace(old, new, 1)

    insert('''# One DP owns at most four EP sender ranks, each with at most 2048 rows.
_BATCH_PREFILL_MAX_RECV = 4 * 2048 * 6''', BUDGET.rstrip())
    insert('''        self.local_dp = local_dp
        self.errors''', '''        self.local_dp = local_dp
        self.max_local_active_rows = min(self.dp_rows[local_dp], _PREFILL_SOURCE_ROWS)
        self.receive_limit = prefill_receive_limit(self.dp_rows, True)
        self.errors''')
    insert('''        if self.dp_rows[self.local_dp] == 0:
            # Count any active source in a scheduler-idle DP before masking it.
            self.errors[1].add_(active.sum(dtype=torch.int32))
            active.zero_()
            ids.zero_()
            return probs
''', '''        if len(active) > self.max_local_active_rows:
            # The eager DP pad appends padding. Keep the tensor's physical
            # shape and count any positive routes beyond its local row budget.
            tail = active[self.max_local_active_rows:]
            self.errors[1].add_(tail.sum(dtype=torch.int32))
            tail.zero_()
            ids[self.max_local_active_rows:].zero_()
''')
    insert("active rows from scheduler-idle DP ranks", "active rows beyond their padded DP source limits")
    insert('''def one_active_prefill_dp(dp_rows, is_extend):
    return (is_extend and dp_rows is not None and len(dp_rows) == 4
            and all(type(rows) is int and rows >= 0 for rows in dp_rows)
            and sum(rows > 0 for rows in dp_rows) == 1 and max(dp_rows) > 128)


''', "")
    insert('''    eligible = (one_active_prefill_dp(dp_rows, get_is_extend_in_batch())
                and tuple(forward_batch.global_num_tokens_cpu or ()) == tuple(dp_rows)''',
           '''    batch_dp_rows = forward_batch.global_num_tokens_padded_cpu
    if batch_dp_rows is None:
        batch_dp_rows = forward_batch.global_num_tokens_cpu
    eligible = (prefill_receive_limit(dp_rows, get_is_extend_in_batch()) is not None
                and tuple(batch_dp_rows or ()) == tuple(dp_rows)''')
    insert('''                and configured_capacity >= _BATCH_PREFILL_MAX_RECV):
            capacity = _BATCH_PREFILL_MAX_RECV''',
           '''                and configured_capacity >= state.receive_limit):
            capacity = state.receive_limit''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.base.read_bytes()
    if sha256(raw).hexdigest() != BASE_WRAPPER:
        raise ValueError("Expected the device-verified single-DP wrapper")
    candidate = bind(raw.decode())
    compile(candidate, str(args.output), "exec")
    args.output.write_text(candidate)
    print(sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
