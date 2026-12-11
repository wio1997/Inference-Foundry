"""Bind a same-provider MC2 decode capacity contrast to the verified graph fixture."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE = "5bdbad9ff8adf2975931883a73a36ecac0a50b26275d616b83ac57fef28c96ab"


def install(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("Expected the approved EP16 graph probe source")
    text = raw.decode()
    text = text.replace("from moe_native_w8_prefill import NativeW8Prefill\n", "")
    key = 'def case(stock, native, rank, world, device, rows):\n'
    value = '''def case(stock, rank, world, device, dp_rows, label):
    rows = dp_rows[rank // 4]
    capacities = (20, max(dp_rows))
    dispatcher = stock.decode_comm.token_dispatcher
    if dispatcher.global_bs != 20 * world:
        raise ValueError("Incumbent MC2 capacity differs from the real graph")
    dispatch_shapes = {}
'''
    if text.count(key) != 1:
        raise ValueError("Expected one shared graph case")
    text = text.replace(key, value)
    text = text.replace("route(sender, rows, world)", "route(sender, dp_rows[sender // 4], world)")
    left = text.index("    def reference():\n")
    right = text.index("    expected = set_inputs(0)\n", left)
    text = text[:left] + '''    def operation(capacity):
        previous = dispatcher.global_bs
        dispatcher.global_bs = capacity * world
        try:
            tally = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device)
            carrier = stock.dispatch(x, device_ids, probs, device_mask, tally, is_prompt=False, do_cpu_sync=False)
            dispatch_shapes[capacity] = list(carrier.dispatch_output.hidden_states.shape)
            out = stock.combine(stock.routed_experts_forward(carrier), carrier)
            return torch.where(device_mask[:, None], out, 0), tally
        finally:
            dispatcher.global_bs = previous

    def reference():
        return operation(capacities[0])

    def candidate():
        return operation(capacities[1])

''' + text[right:]
    text = text.replace('    eager_error = verify(reference(), candidate(), active, expect_counts, expected)\n',
        '''    before, after = reference(), candidate()
    eager_error = verify(before, after, active, expect_counts, expected)
    if not torch.equal(before[0], after[0]):
        raise ValueError(f"MC2 eager output changed for rank {rank}, {label}")
''')
    text = text.replace('        errors.append(verify(graphs[0][1], graphs[1][1], active, expect_counts, expected))\n',
        '''        errors.append(verify(graphs[0][1], graphs[1][1], active, expect_counts, expected))
        if not torch.equal(graphs[0][1][0], graphs[1][1][0]):
            raise ValueError(f"MC2 replay output changed for rank {rank}, {label}")
''')
    text = text.replace("for index in (0, 1, 1, 0):", "for index in (0, 1, 1, 0, 1, 0, 0, 1):")
    text = text.replace('"rank": rank, "rows": rows, "active_rows":',
        '''"rank": rank, "rows": rows, "case": label, "dp_rows": dp_rows, "capacity_per_rank": capacities,
        "dispatch_tensor_shapes": [dispatch_shapes[c] for c in capacities], "bitwise_output_match": True, "active_rows":''')
    left = text.index("    owner = NativeW8Prefill(")
    right = text.index("    dist.destroy_process_group()\n", left)
    text = text[:left] + '''    scenarios = [("uniform10", (10, 10, 10, 10)),
                 ("mixed_max10", (5, 10, 5, 10)), ("uniform5", (5, 5, 5, 5))]
    for label, dp_rows in scenarios:
        print(json.dumps(case(stock, rank, world, device, dp_rows, label)), flush=True)
    dist.barrier()
    print(json.dumps({"rank": rank, "all_graphs_complete": True}), flush=True)
''' + text[right:]
    compile(text, output.name, "exec")
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    install(**vars(parser.parse_args()))
