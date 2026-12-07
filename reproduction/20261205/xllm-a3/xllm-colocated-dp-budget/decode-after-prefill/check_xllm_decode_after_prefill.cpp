/* Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. */

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#define LOG_FIRST_N(...) std::clog

struct Sequence {
  bool chunk = false;
  bool is_chunked_prefill_stage() const { return chunk; }
};

struct Request {
  std::vector<std::shared_ptr<Sequence>> inputs{std::make_shared<Sequence>()};
  const auto& sequences() const { return inputs; }
};

struct RequestPriorityQueue {
  int count = 0;
  bool empty() const { return count == 0; }
  bool supports_sort() const { return true; }
  void push(const std::shared_ptr<Request>&, bool = false) { ++count; }
  void sort(bool) {}
};

bool create_comparator(const char*, bool) { return true; }

struct KVCacheManager {
  struct KVCacheReservation {};
};

enum class CacheCapacityCheck { AVAILABLE_CAPACITY };

struct ScheduleBudget {
  double latency_budget = 0;
};

struct SchedulerState {
  RequestPriorityQueue prefill_queue;
  RequestPriorityQueue chunk_queue;
  RequestPriorityQueue decode_queue;
  std::vector<int> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<int> running_sequences;
  std::vector<std::string> events;
  bool last_step_prefill = false;
  bool decode_admitted = true;
  bool release_after_decode_attempt = false;
  bool waiting_release = false;
};

struct Options {
  bool disaggregated = false;
  int dp = 4;
  int cp = 1;
  int split = 1;
  int proposals = 4;
  bool enable_disagg_pd() const { return disaggregated; }
  int dp_size() const { return dp; }
  int cp_size() const { return cp; }
  int kv_split_size() const { return split; }
  int num_speculative_tokens() const { return proposals; }
  double max_global_tpot_ms() const { return 200; }
  double max_global_ttft_ms() const { return 1000; }
};

class PrefillFirstPolicy {
 public:
  Options options_;
  struct {
    std::string priority_strategy = "fcfs";
    bool enable_chunked_prefill = true;
  } batch_mode_;
  void schedule(SchedulerState&,
                ScheduleBudget&,
                std::vector<std::shared_ptr<Request>>&);
  void handle_running_requests(const std::shared_ptr<Request>&,
                               SchedulerState&) {}
  void reset_batch_state(SchedulerState& state) {
    state.running_requests.clear();
    state.running_sequences.clear();
    state.last_step_prefill = false;
  }
  bool has_pending_block_release(const SchedulerState& state) {
    return state.waiting_release;
  }
  void adjust_latency_budget_and_reorder(RequestPriorityQueue*,
                                         RequestPriorityQueue*,
                                         double&,
                                         bool,
                                         SchedulerState&) {}
  void schedule_decode_restore(SchedulerState& state, ScheduleBudget&) {
    state.events.push_back("restore");
  }
  void schedule_decode_from_queue(RequestPriorityQueue* queue,
                                  SchedulerState& state,
                                  ScheduleBudget&,
                                  std::vector<std::shared_ptr<Request>>&) {
    if (!queue->empty()) {
      state.events.push_back("decode");
      if (state.decode_admitted) {
        state.running_sequences.push_back(1);
      }
      state.waiting_release = state.release_after_decode_attempt;
    }
  }
  void schedule_prefill_from_queue(
      RequestPriorityQueue* queue,
      SchedulerState& state,
      ScheduleBudget&,
      std::vector<std::shared_ptr<Request>>&,
      std::vector<KVCacheManager::KVCacheReservation>&,
      CacheCapacityCheck) {
    if (!queue->empty()) {
      state.events.push_back("prefill");
      state.running_sequences.push_back(1);
    }
  }
};

#include "prefill_first_policy_method.inc"

int main() {
  const char* flag = std::getenv("XLLM_COLOCATED_DECODE_AFTER_PREFILL");
  bool enabled = flag && std::string(flag) == "1";
  PrefillFirstPolicy policy;
  ScheduleBudget budget;
  std::vector<std::shared_ptr<Request>> finished;
  auto run = [&](SchedulerState& state) {
    policy.schedule(state, budget, finished);
  };
  auto both_queued = [] {
    SchedulerState state;
    state.last_step_prefill = true;
    state.chunk_queue.count = 1;
    state.decode_queue.count = 1;
    return state;
  };
  auto mixed = both_queued();
  run(mixed);
  assert(mixed.events.front() == (enabled ? "decode" : "restore"));
  assert(mixed.last_step_prefill != enabled);
  mixed.events.clear();
  run(mixed);
  assert(mixed.events == (std::vector<std::string>{"restore", "prefill"}));

  auto failed = both_queued();
  failed.decode_admitted = false;
  run(failed);
  assert(failed.events ==
         (enabled ? std::vector<std::string>{"decode", "restore", "prefill"}
                  : std::vector<std::string>{"restore", "prefill"}));

  auto pending_release = both_queued();
  pending_release.decode_admitted = false;
  pending_release.release_after_decode_attempt = true;
  run(pending_release);
  assert(pending_release.events ==
         (enabled ? std::vector<std::string>{"decode"}
                  : std::vector<std::string>{"restore", "prefill"}));

  auto decode_only = both_queued();
  decode_only.chunk_queue.count = 0;
  run(decode_only);
  assert(decode_only.events == (std::vector<std::string>{"restore", "decode"}));

  auto prefill_only = both_queued();
  prefill_only.decode_queue.count = 0;
  run(prefill_only);
  assert(prefill_only.events ==
         (std::vector<std::string>{"restore", "prefill"}));

  auto restore = both_queued();
  restore.decode_restore_waiting.push_back(1);
  run(restore);
  assert(restore.events == (std::vector<std::string>{"decode"}));

  for (const auto& options : {Options{true},
                              Options{false, 1},
                              Options{false, 4, 2},
                              Options{false, 4, 1, 2},
                              Options{false, 4, 1, 1, 3}}) {
    policy.options_ = options;
    auto unsupported = both_queued();
    run(unsupported);
    assert(unsupported.events ==
           (std::vector<std::string>{"restore", "prefill"}));
  }
  std::cout << "exclusive scheduler cases passed, opt-in=" << enabled << '\n';
}
