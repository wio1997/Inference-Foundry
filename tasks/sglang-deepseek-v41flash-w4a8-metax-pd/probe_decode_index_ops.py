"""Probe the installed paged and sparse-table Decode Top-K with fixed scores."""

from hashlib import sha256
import faulthandler
import json
import os

import torch

from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged,
    topk_transform_paged_v2,
    topk_transform_sparse,
)


def digest(values):
    return sha256(values.contiguous().cpu().numpy().tobytes()).hexdigest()


def trial(kind, width, rows, ties, *, canonical=False, graph_capture=False, capture_stream=None):
    device = torch.device("cuda:0")
    page_size = 8 if kind == "sparse" else 64
    length = torch.full((rows,), width, dtype=torch.int32, device=device)
    if rows > 1:
        length[:-1] -= 7
    first_page = 7
    num_pages = (width + page_size - 1) // page_size
    page_table = torch.arange(first_page, first_page + num_pages, dtype=torch.int32, device=device)
    page_table = page_table.expand(rows, -1).contiguous()
    score_width = (width + 7) // 8 * 8
    columns = torch.arange(score_width, device=device)[None, :].expand(rows, -1)
    if ties:
        scores = (columns % 4).float()
    elif kind == "sparse":
        # Consecutive positive BF16 bit patterns below infinity form distinct scores.
        scores = ((width - columns + 256).to(torch.int16)).view(torch.bfloat16)
    else:
        scores = (width - columns).float()
    scores = scores.contiguous()
    valid = columns < length[:, None]
    # Deliberately make the masked padding more attractive than every valid score.
    scores.masked_fill_(~valid, 1 << 25)
    values = scores.masked_fill(~valid, -torch.inf)
    expected = values.topk(512, sorted=True).values
    sets, orders = set(), set()
    invalid = 0
    duplicates_seen = out_of_bounds_seen = incorrect_scores_seen = 0
    max_score_gap = 0.0
    plan = plan_topk_v2(length) if kind == "paged_v2" else None
    out = torch.full((rows, 512), -900, dtype=torch.int32, device=device)
    raw = torch.full_like(out, -900) if kind != "sparse" else None
    paged = canonical_paged_topk_v2 if canonical else topk_transform_paged_v2
    sparse = canonical_sparse_topk if canonical else topk_transform_sparse

    def select():
        out.fill_(-900)
        if kind == "paged_v2":
            raw.fill_(-900)
            paged(scores.clone(), length, page_table, out, page_size, plan, raw)
        elif kind == "paged_v1":
            raw.fill_(-900)
            topk_transform_paged(scores.clone(), length, page_table, out, page_size, raw)
        else:
            sparse(scores.clone(), length, page_table, out)

    if graph_capture:
        print(f"Graph warmup {kind} {width} ties={ties}", flush=True)
        select()
        torch.cuda.synchronize()
        print(f"Graph capture {kind} {width} ties={ties}", flush=True)
        graph = torch.cuda.CUDAGraph()
        if capture_stream is None:
            with torch.cuda.graph(graph):
                select()
        else:
            with torch.cuda.stream(capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    select()
                finally:
                    graph.capture_end()
        print(f"Graph replay {kind} {width} ties={ties}", flush=True)
    else:
        graph = None
    for _ in range(8):
        if graph is None:
            select()
        else:
            graph.replay()
        logical = torch.where(out < 0, out, out - first_page * page_size)
        if raw is not None and not torch.equal(logical, raw):
            raise RuntimeError("Paged Top-K logical indices do not match the physical page mapping")
        sorted_positions = logical.sort(dim=-1).values
        duplicates = ((sorted_positions[:, 1:] == sorted_positions[:, :-1]) &
                      (sorted_positions[:, 1:] >= 0)).any(dim=-1)
        valid_positions = ((logical == -1) | ((logical >= 0) & (logical < length[:, None]))).all(dim=-1)
        measured = scores.gather(1, logical.clamp(0, width - 1).long()).masked_fill(logical < 0, -torch.inf)
        identical_values = (measured.sort(dim=-1, descending=True).values == expected).all(dim=-1)
        invalid += int((duplicates | ~valid_positions | ~identical_values).sum().item())
        duplicates_seen += int(duplicates.sum().item())
        out_of_bounds_seen += int((~valid_positions).sum().item())
        incorrect_scores_seen += int((~identical_values).sum().item())
        measured_minimum = measured.amin(dim=-1)
        finite = torch.isfinite(measured_minimum)
        gap = (expected[:, -1].float() - measured_minimum.float()).masked_fill(~finite, 0)
        max_score_gap = max(max_score_gap, float(gap.max().item()))
        sets.add(digest(sorted_positions))
        orders.add(digest(logical))
    return {
        "operator": kind, "width": width, "rows": rows, "ties": ties,
        "canonical": canonical, "graph_capture": graph_capture,
        "invalid_row_repetitions": invalid, "sets_observed": len(sets), "orders_observed": len(orders),
        "duplicate_row_repetitions": duplicates_seen, "out_of_bounds_row_repetitions": out_of_bounds_seen,
        "incorrect_score_row_repetitions": incorrect_scores_seen, "max_selected_minimum_score_gap": max_score_gap,
        "repetitions": 8,
    }


def main():
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The single-card Decode probe requires exactly one visible card")
    free, _ = torch.cuda.mem_get_info()
    if free < 128 * 1024**2:
        raise RuntimeError(f"Insufficient free device memory for the Decode probe: {free}")
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "free_bytes": free,
                      "visible_physical_card": os.environ.get("MACA_VISIBLE_DEVICES")}))
    section = os.environ.get("DECODE_DIAGNOSTIC_SECTION", "all")
    if section == "all":
        for operator, width, rows in (
            ("paged_v2", 513, 1), ("paged_v2", 32768, 8), ("paged_v2", 81920, 8),
            ("sparse", 513, 1), ("sparse", 4096, 8), ("sparse", 16384, 8),
        ):
            for ties in (False, True):
                print(json.dumps(trial(operator, width, rows, ties)), flush=True)
    if "canonical_sparse_topk" in globals():
        faulthandler.dump_traceback_later(45, repeat=True)
        try:
            if section == "canonical":
                try:
                    import sgl_kernel
                except ImportError as error:
                    print(f"Paged v1 extension import unavailable: {error}", flush=True)
                for width in (513, 81920):
                    for ties in (False, True):
                        try:
                            print(json.dumps(trial("paged_v1", width, 8, ties)), flush=True)
                        except (AttributeError, RuntimeError) as error:
                            print(f"Paged v1 unavailable for width={width}, ties={ties}: {error}", flush=True)
            cases = [(operator, width, ties) for operator, width in (("paged_v2", 81920), ("sparse", 16384))
                     for ties in (False, True)]
            if section == "early-graph":
                print("Create an explicit capture stream before testing any Top-K selector", flush=True)
                capture_stream = torch.cuda.Stream(device=0)
                print("Created explicit capture stream", flush=True)
                modes = (True,)
            else:
                capture_stream = None
                modes = (False, True)
            for capture in modes:
                for operator, width, ties in cases:
                    result = trial(operator, width, 8, ties, canonical=True, graph_capture=capture,
                                   capture_stream=capture_stream)
                    print(json.dumps(result), flush=True)
                    if (result["invalid_row_repetitions"], result["sets_observed"],
                        result["orders_observed"]) != (0, 1, 1):
                        raise RuntimeError(f"Canonical Decode probe did not pass for {operator}")
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
