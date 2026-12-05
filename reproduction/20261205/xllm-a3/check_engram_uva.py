"""Check Ascend UVA gather and graph replay on one real A3 logical device."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu  # noqa: F401

from xllm.python.models.deepseek_v41_engram_uva import SharedEngramShard


def main() -> None:
    torch.npu.set_device(0)
    device = torch.device('npu:0')
    rows = 17
    dim = 256
    weights = (torch.arange(rows * dim).reshape(rows, dim) % 117 - 58).to(torch.int8)
    scales = (125 + torch.arange(rows * 8).reshape(rows, 8) % 5).to(torch.uint8)
    expected_table = (
        weights.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    ).to(torch.bfloat16)

    def expected(indices: torch.Tensor) -> torch.Tensor:
        owned = (indices >= 0) & (indices < rows)
        candidates = expected_table[indices.clamp(min=0, max=rows - 1)]
        return torch.where(owned.unsqueeze(-1), candidates, torch.zeros_like(candidates))

    before = torch.tensor([[0, 16, -1], [5, 17, 2]], dtype=torch.int64)
    after = torch.tensor([[16, 1, 8], [-1, 4, 99]], dtype=torch.int64)
    with TemporaryDirectory(prefix='engram-smoke-', dir='/dev/shm') as directory:
        shard = SharedEngramShard(Path(directory), 0, 1, 0, rows, dim)
        shard.load(weights, scales, device)
        indices = before.to(device)
        torch.testing.assert_close(shard.lookup(indices).cpu(), expected(before), rtol=0, atol=0)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.graph(graph, stream=stream):
            output = shard.lookup(indices)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected(before), rtol=0, atol=0)

        indices.copy_(after)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected(after), rtol=0, atol=0)

    print(json.dumps({'eager': 'pass', 'graph_replay_changed_indices': 'pass', 'rows': rows, 'width': dim}))


if __name__ == '__main__':
    main()
