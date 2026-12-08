"""Check the private eager tail state lifecycle with the pinned ForwardMode."""

import json
from types import SimpleNamespace

import torch

import a3_swa_tail_runtime as runtime
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode


class Backend(runtime.A3SwaTailMixin):
    def __init__(self):
        self._v41_enabled = True
        self.graph_mode = False
        self._v41_eager_buffer = object()
        self._v41_kv_sources = (20,)
        self._dsv4_sliding_window_size = 128
        self._dsv4_q_head_num = 32
        self._dsv4_head_dim = 512
        self.cache = torch.empty(16, 128, 1, 1)
        self.token_to_kv_pool = SimpleNamespace(get_swa_buffer=lambda layer: self.cache,
                                                translate_loc_from_full_to_swa=lambda locations: locations + 1024)
        self.source_calls = []
        self.metadata_calls = []
        self._a3_init_tail(SimpleNamespace(spec_algorithm=SimpleNamespace(is_dspark=lambda: True)))

    def _v41_attach_metadata(self, batch):
        assert self._a3_tail_building
        assert self._v41_eager_buffer is not self.full_buffer
        assert batch.extend_num_tokens == len(batch.positions)
        assert batch.out_cache_loc.shape == batch.positions.shape
        self._v41_eager_buffer = object()
        self.forward_metadata.v41 = self._v41_eager_buffer
        self.metadata_calls.append(batch)

    def forward_low_ratio_sources(self, **kwargs):
        self.source_calls.append((self.forward_metadata, kwargs))


def main():
    torch.set_num_threads(1)
    runtime.get_exec = lambda: SimpleNamespace(features=SimpleNamespace(enable_decoder_swa_bounded_replay=True))
    backend = Backend()
    positions = torch.cat((torch.arange(127, 383), torch.arange(197, 204), torch.arange(272, 291)))
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, seq_lens_cpu=torch.tensor([383, 204, 291]),
        seq_lens=torch.tensor([383, 204, 291]), extend_seq_lens_cpu=[256, 7, 19],
        positions=positions, out_cache_loc=torch.arange(positions.numel()), input_ids=positions,
        capture_hidden_mode=CaptureHiddenMode.FULL, return_logprob=True,
        extend_logprob_start_lens_cpu=[256, 7, 0], attn_cp_metadata=None, encoder_swa_replay=False,
    )
    full_v41 = object()
    full = SimpleNamespace(v41=full_v41, swa_page_table=torch.arange(9, dtype=torch.int32).view(3, 3),
                           kernel_metadata={"c1a_metadata": object()})
    backend.forward_metadata = full
    backend.full_buffer = backend._v41_eager_buffer
    runtime_metadata = object()
    bindings = SimpleNamespace(sparse_metadata=lambda *args, **kwargs: runtime_metadata)
    assert backend.late_layer_num_tokens(batch) == 154
    backend._a3_refresh_tail(batch, bindings)
    assert backend.forward_metadata is full and full.v41 is full_v41
    assert backend._v41_eager_buffer is backend.full_buffer
    assert backend.tail_forward_metadata.kernel_metadata["c1a_metadata"] is runtime_metadata
    assert backend.tail_forward_metadata.late_layer_tail.extend_seq_lens_cpu == [128, 7, 19]

    backend.write_tail_source_kv(layer=SimpleNamespace(layer_id=20), x=positions[:, None],
                                 positions=positions, forward_batch=batch)
    source_meta, capture = backend.source_calls[0]
    assert source_meta is full and capture["x"].shape[0] == 282 and capture["run_indexer"] is False
    saved = backend.enter_late_layer_tail(batch)
    assert backend.tail_source_kv_layer_id == 20
    tail = backend.tail_forward_metadata.late_layer_tail
    assert torch.equal(backend.get_swa_out_cache_loc(batch), tail.rows(batch.out_cache_loc) + 1024)
    backend.exit_late_layer_tail(saved, batch)
    assert backend.forward_metadata is full and backend.tail_source_kv_layer_id is None
    assert batch.out_cache_loc.shape == (282,)
    # The peer contributes its actual Decode row count instead of skipping DP exchange.
    batch.forward_mode = ForwardMode.DECODE
    batch.input_ids = torch.arange(3)
    assert backend.late_layer_num_tokens(batch) == 3
    backend._a3_refresh_tail(batch, bindings)
    assert backend.tail_forward_metadata is None and backend.forward_metadata is full
    print(json.dumps({"full_prefill_rows": 282, "tail_rows": 154, "decode_peer_rows": 3,
                      "full_source_publication_and_state_restoration": True}))


if __name__ == "__main__":
    main()
