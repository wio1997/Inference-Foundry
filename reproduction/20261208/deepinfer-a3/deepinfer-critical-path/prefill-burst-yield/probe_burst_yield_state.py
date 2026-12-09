"""Compile the patched scheduling decisions into a four-DP CPU fixture."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def statements(header):
    start = "            const bool resume_prefill = resume_prefill_after_yield;\n"
    finish = "            bool want = (get_gpu_cache_usage()"
    tick = "        schedule_counter += 1;\n"
    tick_end = "            if (nextn > 0) {"
    if any(header.count(anchor) != 1 for anchor in (start, finish, tick)):
        raise ValueError("The scheduler burst anchors do not match")
    decision = start + header.split(start, 1)[1].split(finish, 1)[0]
    counts = header.split(tick, 1)[1].split(tick_end, 1)[0] + "        }\n"
    return decision, counts


def fixture(decision, counts):
    return r'''#include <algorithm>
#include <array>
#include <cassert>
#include <tuple>
#include <vector>

namespace c10d { enum class ReduceOp { MIN }; }
enum class EngineType { NORMAL, PROMPT, COMPLETION };
struct Seq {
    bool finished;
    bool is_finished() const { return finished; }
};
using SequencePtr = Seq*;
struct Outputs { bool prompt_run; std::vector<SequencePtr> scheduled_seqs; };

struct Rank {
    EngineType engine_type = EngineType::NORMAL;
    int max_consecutive_prefill_steps = 4;
    int consecutive_prefill_steps = 0;
    int decode_step = 0;
    int prefill_any_attempt_interval = 8;
    int prefill_attempt_interval = 70;
    bool resume_prefill_after_yield = false;
    bool global_decode_ready = false;
    bool last_any_point = false;
    bool last_all_point = false;
    int boundary_collectives = 0;
    std::vector<int> local_votes;
    std::vector<SequencePtr> running;
    std::vector<std::tuple<SequencePtr, bool>> prompted;

    bool _schedule_decode(int) { return false; }
    int _dp_allreduce(int local, c10d::ReduceOp op) {
        assert(op == c10d::ReduceOp::MIN);
        boundary_collectives++;
        local_votes.push_back(local);
        return global_decode_ready ? 0 : 1;
    }
    bool vote_for_prefill() {
        int acquire = 0;
''' + decision + r'''
        last_any_point = is_any_point;
        last_all_point = is_all_point;
        return true;
    }
    void commit(bool is_prefill) {
        Outputs scheduler_outputs{is_prefill, running};
''' + counts + r'''
    }
};

int main() {
    std::array<Rank, 4> ranks;
    for (auto &rank : ranks) {
        rank.max_consecutive_prefill_steps = 0;
        for (int i = 0; i < 100; i++) {
            assert(rank.vote_for_prefill());
            rank.commit(true);
        }
        assert(rank.boundary_collectives == 0);
        assert(rank.consecutive_prefill_steps == 0);
        rank.max_consecutive_prefill_steps = 4;
    }

    // Pure Prefill does not insert an empty Decode. The empty readiness check
    // is performed once per full burst, not on every following Prefill step.
    for (auto &rank : ranks) {
        for (int i = 0; i < 5; i++) {
            assert(rank.vote_for_prefill());
            rank.commit(true);
        }
        assert(rank.boundary_collectives == 1);
        assert(rank.local_votes.back() == 1);
        assert(rank.consecutive_prefill_steps == 1);
        for (int i = 0; i < 3; i++) {
            assert(rank.vote_for_prefill());
            rank.commit(true);
        }
    }

    // Only one DP leader has a newly prompted sequence. It is not yet in
    // running, but all ranks must select one Decode opportunity together.
    Seq live{false};
    ranks[2].prompted.emplace_back(&live, false);
    for (unsigned i = 0; i < ranks.size(); i++) {
        auto &rank = ranks[i];
        rank.global_decode_ready = true;
        assert(!rank.vote_for_prefill());
        assert(rank.boundary_collectives == 2);
        assert(rank.local_votes.back() == (i == 2 ? 0 : 1));
        rank.commit(false);
        assert(rank.decode_step == 1);
        assert(rank.consecutive_prefill_steps == 0);
        assert(rank.resume_prefill_after_yield);
        assert(rank.vote_for_prefill());
        assert(rank.last_all_point && !rank.last_any_point);
        assert(!rank.resume_prefill_after_yield);
        // A refused resume vote rejoins the ordinary periodic Decode cadence.
        rank.commit(false);
        assert(!rank.vote_for_prefill());
        assert(rank.decode_step == 2);
    }

    // No live Decode comes from finished entries. Running entries are still
    // recognized separately from newly prompted entries.
    Seq done{true};
    Rank finished;
    finished.running.push_back(&done);
    finished.prompted.emplace_back(&done, false);
    finished.consecutive_prefill_steps = finished.max_consecutive_prefill_steps;
    assert(finished.vote_for_prefill());
    assert(finished.local_votes.back() == 1);
    Rank running;
    running.running.push_back(&live);
    running.global_decode_ready = true;
    running.consecutive_prefill_steps = running.max_consecutive_prefill_steps;
    assert(!running.vote_for_prefill());
    assert(running.local_votes.back() == 0);
}
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patched_scheduler", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = args.patched_scheduler.read_bytes()
    code = fixture(*statements(raw.decode()))
    with TemporaryDirectory(prefix="burst-yield-fixture.", dir=args.work_dir.resolve(strict=True)) as tmp:
        source = Path(tmp) / "probe.cpp"
        program = Path(tmp) / "probe"
        source.write_text(code)
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(program)], check=True)
        subprocess.run([str(program)], check=True)
    print(json.dumps({"scope": "CPU fixture executes blocks extracted from the patched scheduler. The collective result is mocked and device serving was not exercised.",
                      "patched_scheduler_sha256": sha256(raw).hexdigest(),
                      "fixture_source_sha256": sha256(code.encode()).hexdigest(), "passed": True}, indent=2))
