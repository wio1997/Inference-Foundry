"""Build the row and explicit SWA metadata for an A3 late-layer prefill tail."""

from dataclasses import dataclass
from itertools import accumulate

import torch


@dataclass(frozen=True)
class TailGeometry:
    query_lengths: tuple[int, ...]
    source_ranges: tuple[tuple[int, int], ...]
    replay_floors: tuple[int, ...]

    @property
    def query_offsets(self) -> tuple[int, ...]:
        return tuple(accumulate(self.query_lengths, initial=0))

    def take_rows(self, full: torch.Tensor) -> torch.Tensor:
        rows = [full.narrow(0, start, count) for start, count in self.source_ranges]
        return rows[0] if len(rows) == 1 else torch.cat(rows)

    def swa_inputs(self, positions: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logical positions within the original per-request paged tables."""
        if window <= 0 or positions.ndim != 1 or positions.shape[0] != sum(self.query_lengths):
            raise ValueError("Expected positions for the full compact tail")
        floors = positions.new_tensor([
            floor for floor, rows in zip(self.replay_floors, self.query_lengths) for _ in range(rows)
        ], dtype=torch.int32)
        positions = positions.to(torch.int32)
        first = torch.maximum(floors, positions - window + 1)
        keys = first[:, None] + torch.arange(window, device=positions.device, dtype=torch.int32)
        keys = keys.masked_fill(keys > positions[:, None], -1)
        return keys.unsqueeze(1), (positions - first + 1).unsqueeze(1)

    def rebase_swa(self, sequence_lengths, table: torch.Tensor, *, window: int, page_size: int):
        """Rebase the ordinary SWA band without moving compressed KV coordinates."""
        if window <= 0 or page_size <= 0 or table.ndim != 2:
            raise ValueError("Expected a positive window and a paged request table")
        if len(sequence_lengths) != len(self.query_lengths) or table.shape[0] != len(sequence_lengths):
            raise ValueError("Expected one original page table per tail request")
        if any((sequence + page_size - 1) // page_size > table.shape[1] for sequence in sequence_lengths):
            raise ValueError("The original page table does not cover the sequence")
        starts = [max(floor, sequence - rows - window + 1, 0)
                  for floor, sequence, rows in zip(self.replay_floors, sequence_lengths, self.query_lengths)]
        lengths = [sequence - start for sequence, start in zip(sequence_lengths, starts)]
        if any(length < rows for length, rows in zip(lengths, self.query_lengths)):
            raise ValueError("The rebased SWA range does not include the tail query")
        page_counts = [(length + page_size - 1) // page_size for length in lengths]
        result_table = table.new_zeros((len(lengths), max(page_counts)))
        aligned = all(start % page_size == 0 for start in starts)
        page_indices, offsets = [], []
        new_page = 0
        for request, (start, length, pages) in enumerate(zip(starts, lengths, page_counts)):
            if aligned:
                first = start // page_size
                result_table[request, :pages].copy_(table[request, first:first + pages])
                continue
            # The last page is padded with the final live slot. The consumer's
            # rebased length masks the padding, avoiding out-of-range reads.
            positions = torch.arange(pages * page_size, device=table.device).clamp_max_(length - 1) + start
            page_indices.append(table[request, positions // page_size].long().view(pages, page_size))
            offsets.append((positions % page_size).view(pages, page_size))
            result_table[request, :pages] = torch.arange(new_page, new_page + pages, device=table.device)
            new_page += pages
        return RebasedSwa(
            result_table, table.new_tensor(lengths), max(lengths),
            None if aligned else torch.cat(page_indices), None if aligned else torch.cat(offsets),
        )


@dataclass(frozen=True)
class RebasedSwa:
    block_table: torch.Tensor
    sequence_lengths: torch.Tensor
    max_sequence_length: int
    page_indices: torch.Tensor | None
    page_offsets: torch.Tensor | None

    def cache(self, original: torch.Tensor) -> torch.Tensor:
        if self.page_indices is None:
            return original
        return original[self.page_indices, self.page_offsets]


def plan_tail(extend_lengths, sequence_lengths, whole_extend, *, tail_rows):
    """Retain a per-request suffix while keeping the original cache coordinates.

    Whole requests keep the normal SWA window. Other requests use the same
    absolute replay floor as the retained SGLang backend, including when the
    current extend is shorter than a full replay window.
    """
    if tail_rows <= 0 or len(extend_lengths) != len(sequence_lengths) or not extend_lengths:
        raise ValueError("Invalid tail geometry")
    if whole_extend is None:
        whole_extend = [False] * len(extend_lengths)
    if len(whole_extend) != len(extend_lengths):
        raise ValueError("Expected a retention flag for every request")

    starts = accumulate(extend_lengths, initial=0)
    ranges, lengths, floors = [], [], []
    for start, extend, sequence, preserve in zip(starts, extend_lengths, sequence_lengths, whole_extend):
        if extend <= 0 or sequence < extend:
            raise ValueError("Invalid per-request extend or sequence length")
        count = extend if preserve else min(extend, tail_rows)
        ranges.append((start + extend - count, count))
        lengths.append(count)
        floors.append(0 if preserve else max(0, sequence - tail_rows))
    return TailGeometry(tuple(lengths), tuple(ranges), tuple(floors))
