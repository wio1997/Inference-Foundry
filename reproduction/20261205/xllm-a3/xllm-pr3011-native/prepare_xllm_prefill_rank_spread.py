"""Keep admitted Prefill chunks on rank and spread only new allocations."""

from hashlib import sha256


SELECTOR = '''int32_t prefer_idle_prefill_rank(const std::vector<size_t>& free_blocks,
                                 const std::vector<bool>& has_prefill,
                                 int32_t fallback,
                                 size_t min_free_blocks) {
  if (fallback < 0 || free_blocks.size() != has_prefill.size() ||
      static_cast<size_t>(fallback) >= has_prefill.size() ||
      !has_prefill[fallback]) {
    return fallback;
  }
  int32_t chosen = fallback;
  size_t largest_free = 0;
  for (size_t rank = 0; rank < has_prefill.size(); ++rank) {
    if (!has_prefill[rank] && free_blocks[rank] >= min_free_blocks &&
        free_blocks[rank] > largest_free) {
      chosen = static_cast<int32_t>(rank);
      largest_free = free_blocks[rank];
    }
  }
  return chosen;
}

'''

ASSIGNMENT = '''      auto* const manager = state.kv_cache_manager;
      const int32_t normal_rank = manager->select_dp_rank();
      int32_t rank = normal_rank;
      static const bool spread_new_prefills = [] {
        const char* enabled = std::getenv("XLLM_SPREAD_NEW_PREFILLS");
        return enabled != nullptr && enabled[0] == '1' && enabled[1] == '\\0';
      }();
      if (spread_new_prefills && batch_mode_.enable_chunked_prefill &&
          !options_.enable_disagg_pd() && options_.dp_size() > 1 &&
          prefill_sequence->kv_state().kv_cache_tokens_num() == 0) {
        std::vector<bool> has_prefill(options_.dp_size(), false);
        auto observe = [&](const Sequence* selected) {
          if (selected != nullptr && selected->is_prefill_stage() &&
              selected->dp_rank() >= 0 && selected->dp_rank() < options_.dp_size()) {
            has_prefill[selected->dp_rank()] = true;
          }
        };
        for (const auto* selected : state.running_sequences) {
          observe(selected);
        }
        for (const auto* selected : prefill_sequences) {
          observe(selected);
        }
        if (normal_rank >= 0 && normal_rank < options_.dp_size() &&
            has_prefill[normal_rank] && manager->block_size() > 0) {
          const size_t block_size = manager->block_size();
          const size_t required = prefill_sequence->num_tokens();
          const size_t prompt_blocks = required / block_size + (required % block_size != 0);
          rank = prefer_idle_prefill_rank(manager->num_free_blocks(),
                                          has_prefill,
                                          normal_rank,
                                          prompt_blocks);
          if (rank != normal_rank) {
            // Keep the same whole-prompt admission check before selecting a
            // different already provisioned device group.
            prefill_sequence->set_dp_rank(rank);
            admission_reservations.emplace_back(prefill_sequence.get(), required);
            const auto capacity = manager->check_cache_capacity(admission_reservations, capacity_check);
            admission_reservations.pop_back();
            if (capacity != CacheCapacityStatus::CAN_ATTEMPT) {
              rank = normal_rank;
            } else {
              LOG_FIRST_N(INFO, 32) << "[spread_new_prefills] from=" << normal_rank
                                    << " to=" << rank << " prompt_blocks=" << prompt_blocks;
            }
          }
        }
      }
      prefill_sequence->set_dp_rank(rank);'''


def prepare_after_trace(path):
    text = path.read_text()
    anchor = 'inline size_t maybe_align_cp_chunk_tokens('
    assignment = '      prefill_sequence->set_dp_rank(state.kv_cache_manager->select_dp_rank());'
    if text.count(anchor) != 1 or text.count(assignment) != 1 or '#include <cstdlib>' not in text:
        raise ValueError('Unexpected Prefill scheduler before rank selection')
    updated = text.replace(anchor, SELECTOR + anchor, 1).replace(assignment, ASSIGNMENT, 1)
    path.write_text(updated)
    return sha256(updated.encode()).hexdigest()
