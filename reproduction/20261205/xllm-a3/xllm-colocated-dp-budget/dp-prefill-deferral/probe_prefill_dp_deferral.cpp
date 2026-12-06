#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/kv_cache/manager/block_manager_pool.h"
#include "core/scheduler/scheduler_policy.h"
#include "framework/model/model_args.h"

namespace {

using namespace xllm;

std::shared_ptr<Request> make_request(const std::string& id, int32_t rank) {
  const std::vector<int32_t> prompt(8, 1);
  StoppingChecker stop;
  stop.set_max_generated_tokens(1);
  stop.set_max_context_len(64);
  stop.set_ignore_eos(true);
  RequestState state("x", prompt, RequestSamplingParam{}, SchedulerParam{},
                     stop, 64, 1, 1, false, false, false, false, false,
                     [](const RequestOutput&) { return true; }, nullptr);
  auto request = std::make_shared<Request>(id, id, id, std::move(state), id);
  request->sequences()[0]->set_dp_rank(rank);
  return request;
}

bool run_case(bool use_cap, bool partial_prefill) {
  BlockManagerPool::Options cache_options;
  cache_options.num_blocks(128).block_size(1).max_seqs_per_batch(16)
      .enable_prefix_cache(false);
  BlockManagerPool cache(cache_options, /*dp_size=*/2);

  SchedulerOptions options;
  options.max_tokens_per_batch(8).max_tokens_per_chunk_for_prefill(4)
      .max_seqs_per_batch(8).dp_size(2).kv_split_size(1)
      .enable_chunked_prefill(true).enable_prefix_cache(false)
      .enable_latency_aware_schedule(false);
  const ModelArgs model{};
  BatchMode mode{.enable_mix_batch = false,
                 .enable_chunked_prefill = true,
                 .priority_strategy = "fcfs"};
  PrefillFirstPolicy policy(mode, options);

  DequeQueue prefill_queue, chunk_queue, decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_budgets;
  std::vector<std::shared_ptr<Request>> finished;
  bool last_step_prefill = false;
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_budgets,
      .kv_cache_manager = &cache,
      .profile_manager = nullptr,
      .output_dispatcher = nullptr,
      .model_args = model,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = false,
  };

  auto blocked = make_request("group0", 0);
  auto ready = make_request("group1", 1);
  if (partial_prefill) {
    auto* sequence = blocked->sequences()[0].get();
    if (!cache.allocate(sequence, 4)) {
      return false;
    }
    sequence->kv_state().set_kv_cache_tokens_num(4);
  }
  auto& blocked_queue = partial_prefill ? chunk_queue : prefill_queue;
  blocked_queue.push(blocked, /*if_back=*/true);
  prefill_queue.push(ready, /*if_back=*/true);

  ScheduleBudget budget{
      .remaining_token_budget = use_cap ? 4u : 8u,
      .remaining_seq_budget = 8,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
      .dp_group_token_caps = use_cap ? std::vector<size_t>{4, 4} : std::vector<size_t>{},
      .dp_group_token_used = use_cap ? std::vector<size_t>{4, 0} : std::vector<size_t>{},
  };
  policy.schedule(state, budget, finished);
  const bool blocked_still_waiting = !blocked_queue.empty() && blocked_queue.top() == blocked;
  const bool other_group_scheduled = !running_sequences.empty() &&
      running_sequences.back() == ready->sequences()[0].get();
  const bool pass = other_group_scheduled && running_requests.size() == (use_cap ? 1u : 2u) &&
      running_budgets.size() == (use_cap ? 1u : 2u) && blocked_still_waiting == use_cap &&
      budget.remaining_token_budget == 0 && finished.empty() && decode_queue.empty();
  std::cout << "cap=" << use_cap << " continuation=" << partial_prefill
            << " waiting=" << blocked_still_waiting << " running_requests=" << running_requests.size()
            << " scheduled_sequences=" << running_sequences.size() << " other_dp_runs="
            << other_group_scheduled << " pass=" << pass << '\n';
  cache.deallocate(blocked.get());
  cache.deallocate(ready.get());
  return pass;
}

}  // namespace

int main() {
  bool ok = true;
  for (bool cap : {false, true}) {
    for (bool continuation : {false, true}) {
      ok = run_case(cap, continuation) && ok;
    }
  }
  return ok ? 0 : 1;
}
