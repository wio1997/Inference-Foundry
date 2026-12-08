"""Generate a patch for bounded prefill while a colocated DP rank is decoding."""

import argparse
import ast
import difflib
from pathlib import Path


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source match for {old.splitlines()[0]}")
    return source.replace(old, new, 1)


def scheduler(source):
    source = replace(source, '        use_cpu_dp_group = dp_group->getBackendName() == "gloo";', '''        mixed_prefill_max_tokens = py::getattr(scheduler_config, "mixed_prefill_max_tokens", py::int_(0)).cast<int>();
        TORCH_CHECK(mixed_prefill_max_tokens == 0 ||
            (chunked_prefill && mixed_prefill_max_tokens >= std::max({block_size, cp_align, lookahead_tokens}) &&
             mixed_prefill_max_tokens <= max_num_batched_tokens),
            "mixed prefill budget must be zero or a valid chunked-prefill budget");
        use_cpu_dp_group = dp_group->getBackendName() == "gloo";''')
    source = replace(source, '            return _schedule_prefill(acquire);',
                     '            return _schedule_prefill(acquire, max_num_batched_tokens);')
    source = replace(source, '''            bool is_any_point = (decode_step != 0) && (decode_step % prefill_any_attempt_interval == 0);''', '''            if (yield_after_mixed_prefill) {
                yield_after_mixed_prefill = false;
                return _schedule_decode(acquire);
            }
            bool is_any_point = (decode_step != 0) && (decode_step % prefill_any_attempt_interval == 0);''')
    source = replace(source, '''            bool do_prefill;
            if (is_any_point) {''', '''            bool do_prefill;
            bool mixed = false;
            if (mixed_prefill_max_tokens > 0) {
                const int radix = dp_size + 1;
                const bool has_decode = std::any_of(running.begin(), running.end(),
                    [](const SequencePtr &seq) { return !seq->is_finished(); });
                // A single all-reduce produces both counts without a carry from want.
                const int votes = _dp_allreduce(static_cast<int>(want) + radix * has_decode, c10d::ReduceOp::SUM);
                const int prefill_ranks = votes % radix;
                do_prefill = is_any_point ? prefill_ranks != 0 : prefill_ranks == dp_size;
                mixed = votes >= radix;
            } else if (is_any_point) {''')
    source = replace(source, '                outputs = _schedule_prefill(acquire);', '''                const int batch_tokens = mixed ? mixed_prefill_max_tokens : max_num_batched_tokens;
                outputs = _schedule_prefill(acquire, batch_tokens);''')
    source = replace(source, '            if (outputs) {\n                return outputs;', '''            // Even a DP rank with an empty local prefill must select the same next mode.
            yield_after_mixed_prefill = mixed;
            if (outputs) {
                return outputs;''')
    source = replace(source, '    std::unique_ptr<SchedulerOutputs> _schedule_prefill(BlockManagerMutexAcquire &acquire) {',
                     '    std::unique_ptr<SchedulerOutputs> _schedule_prefill(BlockManagerMutexAcquire &acquire, int batch_tokens) {')
    start = source.index('    std::unique_ptr<SchedulerOutputs> _schedule_prefill(')
    boundary = source.index('    /// decode（completion）调度', start)
    original = source[start:boundary]
    # The existing image-boundary adjustment uses the hard allocation limit.
    changed = original.replace('(max_num_batched_tokens - num_batched_tokens)', '(batch_tokens - num_batched_tokens)')
    if changed == original or changed.count('(batch_tokens - num_batched_tokens)') != 2:
        raise ValueError("Unexpected prefill token-budget source")
    changed = replace(changed, '            if (prefill_sum_seqlen_k_remain < seq->get_len()) {', '''            if (batch_tokens != max_num_batched_tokens && num_batched_tokens >= batch_tokens) {
                break;
            }
            if (prefill_sum_seqlen_k_remain < seq->get_len()) {''')
    source = source[:start] + changed + source[boundary:]
    return replace(source, '    int prefill_any_attempt_interval;\n};', '''    int prefill_any_attempt_interval;
    int mixed_prefill_max_tokens;
    bool yield_after_mixed_prefill = false;
};''')


def config(source):
    return replace(source, '        self.prefill_any_attempt_interval = prefill_any_attempt_interval\n',
                   '        self.prefill_any_attempt_interval = prefill_any_attempt_interval\n'
                   '        self.mixed_prefill_max_tokens = envs.DEEPINFER_MIXED_PREFILL_MAX_TOKENS\n')


def environ(source):
    return replace(source, '    DEEPINFER_ZERO_OVERHEAD_SCHEDULING = EnvVar.bool()\n',
                   '    DEEPINFER_MIXED_PREFILL_MAX_TOKENS = EnvVar.int(default=0)\n'
                   '    "Chunk budget while a colocated DP rank decodes. The full budget enables yielding only. Zero disables it."\n'
                   '    DEEPINFER_ZERO_OVERHEAD_SCHEDULING = EnvVar.bool()\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    names = {"csrc/engine/scheduler.hpp": scheduler, "deepinfer/config.py": config, "deepinfer/environ.py": environ}
    sections = []
    for file, edit in names.items():
        old = (args.source / file).read_text()
        changed = edit(old)
        if file.endswith(".py"):
            ast.parse(changed, filename=file)
        sections.extend(difflib.unified_diff(old.splitlines(keepends=True), changed.splitlines(keepends=True),
                                             f"a/{file}", f"b/{file}"))
    with args.output.open("x") as patch:
        patch.write("".join(sections))


if __name__ == "__main__":
    main()
