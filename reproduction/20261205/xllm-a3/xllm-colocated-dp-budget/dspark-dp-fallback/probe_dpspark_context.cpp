#include <iostream>

#include <torch/torch.h>

#include "core/framework/model/model_input_types.h"
#include "core/framework/model/model_output.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/draft_extend_input.h"
#include "core/framework/speculative/embedding_cache.h"

int main() {
  using namespace xllm;
  const auto primary = torch::tensor({{10.f, 11.f}, {20.f, 21.f},
                                      {30.f, 31.f}, {40.f, 41.f}});
  const auto aux = torch::tensor({{1.f, 2.f}, {3.f, 4.f}, {5.f, 6.f}, {7.f, 8.f}});
  const auto indices = torch::tensor({2, 0}, torch::kInt64);
  const auto selected = aux.index_select(0, indices);
  const ModelOutput model(primary, torch::Tensor(), aux);
  BatchInputMeta local;
  local.batch_forward_type = BatchForwardType::DECODE;
  local.q_max_seq_len = 1;
  local.num_sequences = 2;
  ParallelInput dp;
  dp.dp_global_token_nums = {2, 1, 8, 1};
  dp.raw_dp_global_token_nums = {2, 0, 8, 0};
  dp.dp_is_decode = {1, 0, 0, 0};

  SampleOutput original;
  output_spec_hidden_states(original, model, indices, {}, local, false, false);
  const bool missing_on_old_contract = !original.selected_embeddings.defined() &&
      torch::equal(original.embeddings, selected);

  const bool decode_with_prefill_peer = decode_has_active_prefill_peer(local, dp);
  SampleOutput fallback;
  output_spec_hidden_states(fallback, model, indices, {}, local,
                            false, false, decode_with_prefill_peer);
  const bool contexts = fallback.selected_embeddings.defined() &&
      torch::equal(fallback.embeddings, aux) &&
      torch::equal(fallback.selected_embeddings, selected);
  bool cache_order = false;
  if (contexts) {
    EmbeddingCache cache(2, EmbeddingCache::Retention::LAST_TWO);
    cache.write_prefill_target_context(
        {0, 1}, {"first", "second"}, torch::tensor({41, 72}, torch::kInt64),
        fallback.selected_embeddings, indices, {});
    const auto tail = cache.read_decode_states({0, 1}, {"first", "second"});
    cache_order = tail[0].token_id == 41 && tail[1].token_id == 72 &&
        torch::equal(tail[0].embedding, aux[2]) &&
        torch::equal(tail[1].embedding, aux[0]);
  }

  dp.dp_is_decode = {1, 0, 1, 0};
  const bool ignores_padded_idle_groups = !decode_has_active_prefill_peer(local, dp);
  dp.dp_is_decode = {1, 0};
  const bool ignores_incomplete_metadata = !decode_has_active_prefill_peer(local, dp);
  dp.dp_is_decode = {1, 0, 0, 0};
  local.num_sequences = 0;
  const bool ignores_empty_local_rank = !decode_has_active_prefill_peer(local, dp);
  local.num_sequences = 2;
  local.q_max_seq_len = 5;
  const bool ignores_expanded_verification = !decode_has_active_prefill_peer(local, dp);
  SampleOutput verification;
  output_spec_hidden_states(verification, model, indices, {}, local, false, false);
  const bool keeps_verification = torch::equal(verification.embeddings, aux) &&
      torch::equal(verification.selected_embeddings, selected);
  SampleOutput draft;
  output_spec_hidden_states(draft, model, indices, {}, local, true, false, true);
  const bool keeps_draft = !draft.selected_embeddings.defined() &&
      torch::equal(draft.embeddings, selected);
  std::cout << "legacy_selected_missing=" << missing_on_old_contract
            << " peer_prefill_detected=" << decode_with_prefill_peer
            << " full_and_selected=" << contexts << " cache_order=" << cache_order
            << " padded_idle_ignored=" << ignores_padded_idle_groups
            << " incomplete_metadata_ignored=" << ignores_incomplete_metadata
            << " local_empty_ignored=" << ignores_empty_local_rank
            << " expanded_verify_ignored=" << ignores_expanded_verification
            << " verify_unchanged=" << keeps_verification
            << " draft_unchanged=" << keeps_draft << '\n';
  return missing_on_old_contract && decode_with_prefill_peer && contexts && cache_order &&
          ignores_padded_idle_groups && ignores_incomplete_metadata &&
          ignores_empty_local_rank && ignores_expanded_verification &&
          keeps_verification && keeps_draft ? 0 : 1;
}
