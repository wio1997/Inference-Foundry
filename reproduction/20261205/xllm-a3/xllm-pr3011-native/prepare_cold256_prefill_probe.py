"""Add an opt-in Prefill decision log to the pinned #3011 scheduler policy."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA = "ac4392f0378b64ab105f0785f193bfd6868f7eebc212fad6280d48544791abad"

TRACE = """bool cold_prefill_trace_enabled() {
  static const bool enabled = [] {
    const char* flag = std::getenv("XLLM_COLD256_PREFILL_TRACE");
    return flag && flag[0] == '1' && flag[1] == '\\0';
  }();
  return enabled;
}

void trace_cold_prefill(const char* event,
                        const Sequence& sequence,
                        const SchedulerState& state,
                        const ScheduleBudget& budget,
                        size_t selected_tokens = 0) {
  if (!cold_prefill_trace_enabled() || sequence.num_prompt_tokens() != 262144) {
    return;
  }
  const auto now = absl::Now();
  struct Wait {
    std::string request;
    const char* event = nullptr;
    int32_t dp = -1;
    absl::Time at = absl::InfinitePast();
  };
  // Empty-batch retry can run every millisecond. Keep state changes and a
  // heartbeat for repeated denials instead of logging every empty retry.
  static thread_local Wait last_wait;
  if (selected_tokens == 0) {
    const auto dp = sequence.dp_rank();
    if (last_wait.event == event && last_wait.dp == dp &&
        last_wait.request == sequence.request_id() &&
        now - last_wait.at < absl::Seconds(1)) {
      return;
    }
    last_wait = {sequence.request_id(), event, dp, now};
  }
  LOG(INFO) << "[cold256_prefill_trace] event=" << event
            << " rid=" << sequence.request_id()
            << " dp=" << sequence.dp_rank()
            << " kv_tokens=" << sequence.kv_state().kv_cache_tokens_num()
            << " selected_tokens=" << selected_tokens
            << " new_queue=" << state.prefill_queue.size()
            << " chunk_queue=" << state.chunk_queue.size()
            << " decode_queue=" << state.decode_queue.size()
            << " remaining_batch_tokens=" << budget.remaining_token_budget
            << " available_seq_slots=" << budget.remaining_seq_budget;
}

"""


def insert_once(text, anchor, addition):
    if text.count(anchor) != 1:
        raise ValueError(f"Expected one pinned anchor for {addition.splitlines()[0]}")
    return text.replace(anchor, addition + anchor)


def prepare(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected #3011 scheduler policy source")
    text = raw.decode()
    text = insert_once(text, "#include <glog/logging.h>\n", "#include <absl/time/time.h>\n")
    text = insert_once(text, "#include <limits>\n", "#include <cstdlib>\n")
    text = insert_once(text, "#include \"common/metrics.h\"\n", "#include <string>\n\n")
    text = insert_once(text, "inline size_t maybe_align_cp_chunk_tokens(", TRACE)
    text = insert_once(text, "  while (has_schedule_budget()) {\n",
                       "  if (cold_prefill_trace_enabled() && !has_schedule_budget() &&\n"
                       "      !queue->top()->sequences().empty()) {\n"
                       "    trace_cold_prefill(\"round_budget\", *queue->top()->sequences().front(), state, budget);\n"
                       "  }\n")
    start = text.index("SchedulerPolicy::schedule_one_prefill_request(")
    end = text.index("size_t SchedulerPolicy::compute_prefill_tokens(", start)
    policy = text[start:end]
    policy = insert_once(policy, "    return PrefillScheduleResult::BLOCKS_EXHAUSTED;\n  }",
                         "    if (!request->sequences().empty()) {\n"
                         "      trace_cold_prefill(\"kv_utilization_threshold\", *request->sequences().front(), state, budget);\n"
                         "    }\n")
    policy = insert_once(policy, "        result = PrefillScheduleResult::STOPPED;\n",
                         "        trace_cold_prefill(\"no_dp_prefill_slot\", *prefill_sequence, state, budget);\n")
    policy = insert_once(policy, "    if (num_tokens == 0) {\n",
                         "    if (num_tokens == 0 && prefill_sequence->num_need_compute_tokens() != 0) {\n"
                         "      trace_cold_prefill(\"token_budget\", *prefill_sequence, state, budget);\n"
                         "    }\n")
    policy = insert_once(policy, "        result = PrefillScheduleResult::BUDGET_EXHAUSTED;\n",
                         "        trace_cold_prefill(\"latency_budget\", *prefill_sequence, state, budget);\n")
    policy = insert_once(policy, "          result = PrefillScheduleResult::BLOCKS_EXHAUSTED;\n",
                         "          trace_cold_prefill(\"wait_for_cache_capacity\", *prefill_sequence, state, budget);\n")
    policy = insert_once(policy, "      allocation_deferred = true;\n",
                         "      trace_cold_prefill(\"allocation_deferred\", *prefill_sequence, state, budget);\n")
    policy = insert_once(policy, "    prefill_sequences_budget.emplace_back(actual_tokens);\n",
                         "    trace_cold_prefill(\"selected\", *prefill_sequence, state, budget, actual_tokens);\n")
    with output.open("x") as stream:
        stream.write(text[:start] + policy + text[end:])
    return sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(prepare(args.source, args.output))
