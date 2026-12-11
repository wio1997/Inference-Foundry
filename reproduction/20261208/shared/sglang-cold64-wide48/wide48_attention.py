"""Extend the tested TP4 query/QLI paths to an optional 12288-token step."""

from stage_compact_prefill import once


FLAG_NAME = "SGLANG_TASK18_WIDE_PREFILL_48K"


def model_code(source):
    source = once(source, "        self._prefill_q_lora_replicated = None\n        self._prefill_compact_wo_a = False\n",
                  "        self._prefill_q_lora_replicated = {}\n        self._prefill_compact_wo_a = {}\n")
    source = once(source, "        self._prefill_local_query_hits = 0\n", "        self._prefill_local_query_hits = {}\n")
    source = once(source, "        if self._prefill_q_lora_replicated is None:\n",
                  "        width = q_lora.shape[0]\n        if width not in self._prefill_q_lora_replicated:\n")
    source = once(source, "assert tuple(q_lora.shape) == (8192, 1280) and q_lora.dtype == torch.bfloat16",
                  "assert tuple(q_lora.shape) == (width, 1280) and q_lora.dtype == torch.bfloat16\n"
                  "            assert width == 4 * (rows.stop - rows.start)")
    scope = "            if os.environ.get('SGLANG_TASK18_COMPACT_WO_A') == '1':\n"
    source = once(source, scope,
                  "            if width >= 8192 and os.environ.get('SGLANG_TASK18_COMPACT_WO_A') == '1':\n")
    first = source.index("            contiguous = q_lora.contiguous()", source.index("def _local_prefill_query_rows"))
    last = source.index("        return rows\n", first)
    method = source[first:last]
    method = method.replace("self._prefill_q_lora_replicated", "self._prefill_q_lora_replicated[width]")
    method = method.replace("self._prefill_compact_wo_a", "self._prefill_compact_wo_a[width]")
    method = once(method, """        self._prefill_local_query_hits += 1
        if self._prefill_local_query_hits == 1 or self._prefill_local_query_hits % 16 == 0:
            logger.info('TASK18_LOCAL_QUERY_HIT rank=%d layer=%d hits=%d rows=2048',
                        get_parallel().tp_rank, self.layer_id, self._prefill_local_query_hits)
""", """        hits = self._prefill_local_query_hits.get(width, 0) + 1
        self._prefill_local_query_hits[width] = hits
        if hits == 1 or hits % 16 == 0:
            logger.info('TASK18_LOCAL_QUERY_HIT rank=%d layer=%d hits=%d rows=%d',
                        get_parallel().tp_rank, self.layer_id, hits, rows.stop - rows.start)
""")
    source = source[:first] + method + source[last:]
    source = once(source, "q = q.view(2048, self.n_heads, self.head_dim)", "q = q.view(-1, self.n_heads, self.head_dim)")
    source = once(source, "if self._prefill_compact_wo_a:\n", "if self._prefill_compact_wo_a.get(x.shape[0], False):\n")
    source = once(source, "                    hits = self._prefill_local_query_hits\n",
                  "                    hits = self._prefill_local_query_hits[x.shape[0]]\n")
    return once(source, """logger.info('TASK18_COMPACT_WO_A_HIT rank=%d layer=%d hits=%d rows=2048',
                                    get_parallel().tp_rank, self.layer_id, hits)""",
                """logger.info('TASK18_COMPACT_WO_A_HIT rank=%d layer=%d hits=%d rows=%d',
                                    get_parallel().tp_rank, self.layer_id, hits, q.shape[0])""")


def backend_code(source):
    return once(source, """            start = context['rank'] * 2048
            return slice(start, start + 2048)
""", """            local_rows = context['local_rows']
            start = context['rank'] * local_rows
            return slice(start, start + local_rows)
""")


def exchange_code(source):
    source = once(source, "import os\n", "import os\nfrom pathlib import Path\n")
    env = "COMPACT_ENABLED = os.environ.get('SGLANG_TASK18_COMPACT_WO_A') == '1'\n"
    source = once(source, env, env + f"WIDE_ENABLED = os.environ.get('{FLAG_NAME}') == '1'\n")
    source = once(source, "not graph and rows == 8192", 
                  "not graph and (rows == 8192 or (WIDE_ENABLED and rows in (4096, 12288)))")
    old_input = """    def full_input(self):
        import torch
        if self.qrecv is None:
            self.qrecv = torch.empty((4, 2048, 16, 512), device=self.device, dtype=torch.bfloat16)
            self.qwide = self.qrecv.new_empty((2048, 64, 512))
"""
    source = once(source, old_input, """    def full_input(self, local_rows=2048):
        import torch
        elements = 4 * local_rows * 16 * 512
        if self.qrecv is None or self.qrecv.numel() < elements:
            if self.qrecv is not None:
                self.qrecv.record_stream(self.stream)
                self.qwide.record_stream(self.stream)
            self.qrecv = torch.empty(elements, device=self.device, dtype=torch.bfloat16)
            self.qwide = torch.empty_like(self.qrecv)
        return self.qrecv[:elements].view(4, local_rows, 16, 512), self.qwide[:elements].view(local_rows, 64, 512)
""")
    source = once(source, """        weight_elements = 8 * 1024 * 4096
        storage = self.return_storage(weight_elements + 4 * 2048 * 2 * 1024)""",
                  """        local_rows = wide.shape[0]
        weight_elements = 8 * 1024 * 4096
        storage = self.return_storage(weight_elements + 4 * local_rows * 2 * 1024)""")
    for old,new in [
        ("[weight_elements:].view(4, 2048, 2, 1024)", "[weight_elements:].view(4, local_rows, 2, 1024)"),
        ("first = rank * 2048", "first = rank * local_rows"),
        ("slice(first, first + 2048)", "slice(first, first + local_rows)"),
        ("wide.view(2048, 8, 4096)", "wide.view(local_rows, 8, 4096)"),
        ("wide.new_empty((8192, 2, 1024))", "wide.new_empty((4 * local_rows, 2, 1024))"),
    ]:
        source = once(source, old,new)
    source = once(source, """    device = fb.positions.device
    if backend._g48_workspace is None:
""", """    # The long-context shadow is pinned to 8192-row raw inputs.
    gate = os.environ.get('SGLANG_G48_VALIDATE_DIR')
    if rows != 8192 and gate and (Path(gate) / 'ARMED').is_file():
        return None
    local_rows = rows // 4
    device = fb.positions.device
    if backend._g48_workspace is None:
""")
    source = once(source, """    local_end = end - 8192 + 2048 * (rank + 1)
    cu = torch.tensor([0, 2048], dtype=torch.int32, device=device)
""", """    local_end = end - rows + local_rows * (rank + 1)
    cu = torch.tensor([0, local_rows], dtype=torch.int32, device=device)
""")
    source = once(source, "max_seqlen_q=2048", "max_seqlen_q=local_rows")
    source = once(source, "    for ratio in RATIOS:\n",
                  "    for ratio in (RATIOS if rows != 4096 else (2,)):\n")
    source = once(source, "return dict(plans=plans, rank=rank, end=end, local_end=local_end,",
                  "return dict(plans=plans, rank=rank, end=end, local_end=local_end, rows=rows, local_rows=local_rows,")
    source = once(source, "    expected_query = (2048, 64, 512) if local_query else (8192, 16, 512)",
                  "    rows, local_rows = context['rows'], context['local_rows']\n"
                  "    expected_query = (local_rows, 64, 512) if local_query else (rows, 16, 512)")
    source = once(source, "args['cmp_sparse_indices'].shape != (8192, 1, 512)",
                  "args['cmp_sparse_indices'].shape != (rows, 1, 512)")
    source = once(source, "start = context['rank'] * 2048", "start = context['rank'] * local_rows")
    source = once(source, "[start:start+2048]", "[start:start+local_rows]")
    source = once(source, """        if not local_query:
            ws.full_input()
            dist.all_to_all_single(ws.qrecv.view(8192, 16, 512), q, group=context['group'])
            ws.qwide.view(2048, 4, 16, 512).copy_(ws.qrecv.permute(1, 0, 2, 3))
        wide, _ = bindings.sparse(q if local_query else ws.qwide, **call)
""", """        projected = q
        if not local_query:
            qrecv, qwide = ws.full_input(local_rows)
            dist.all_to_all_single(qrecv.view(rows, 16, 512), q, group=context['group'])
            qwide.view(local_rows, 4, 16, 512).copy_(qrecv.permute(1, 0, 2, 3))
            projected = qwide
        wide, _ = bindings.sparse(projected, **call)
""")
    source = once(source, "sender = ws.return_storage(8192 * 16 * 512).view(4, 2048, 16, 512)",
                  "sender = ws.return_storage(rows * 16 * 512).view(4, local_rows, 16, 512)")
    source = once(source, "wide.reshape(2048, 4, 16, 512)", "wide.reshape(local_rows, 4, 16, 512)")
    return once(source, "wide.new_empty((8192, 16, 512))", "wide.new_empty((rows, 16, 512))")


def qli_code(source):
    source = once(source, "_LOGGED = set()\n", f"_LOGGED = set()\nWIDE_ENABLED = os.environ.get('{FLAG_NAME}') == '1'\n")
    source = once(source, "and rows == 8192 and batch_size == 1",
                  "and (rows == 8192 or (WIDE_ENABLED and rows == 12288)) and batch_size == 1")
    source = once(source, "key_log = (self.tp_rank, mode)", "key_log = (self.tp_rank, plan.total_rows, mode)")
    return once(source, "key_log = (parallel.tp_rank, 'enabled')", "key_log = (parallel.tp_rank, rows, 'enabled')")


def qli_preparation(source):
    source = once(source, "import torch\n", "import logging\nimport torch\n")
    source = once(source, "from qli_query_rows import call_local_qli\n",
                  "from qli_query_rows import call_local_qli\n\n_WIDE_REPORTED = set()\n")
    return once(source, "    assert plan.world==4 and plan.rows==2048 and plan.total_rows==8192\n",
                """    assert plan.world == 4 and plan.total_rows in (8192, 12288) and plan.rows * 4 == plan.total_rows
    marker = (partition.tp_rank, plan.ratio, mode)
    if plan.total_rows == 12288 and marker not in _WIDE_REPORTED:
        _WIDE_REPORTED.add(marker)
        logging.getLogger(__name__).info('TASK18_WIDE48_QLI rank=%d ratio=%d mode=%d rows=3072', *marker)
""")
