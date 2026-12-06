#include <array>
#include <cassert>
#include <iostream>

#include "prefill_coalesce.hpp"

int main() {
    constexpr int patience = 4;
    std::array<PrefillCoalesce, 4> ranks;

    assert(ranks[0].vote(true, false, patience) == 1);
    assert(ranks[1].vote(true, false, patience) == 1);
    assert(ranks[2].vote(false, false, patience) == 0);
    assert(ranks[3].vote(false, false, patience) == 0);
    ranks[0].reset();
    ranks[1].reset();

    for (int poll = 1; poll < patience; ++poll) {
        assert(ranks[2].vote(true, false, patience) == 1);
    }
    assert(ranks[2].vote(true, false, patience) == 2);
    assert(ranks[2].vote(true, false, patience) == 2);
    ranks[2].reset();
    assert(ranks[2].vote(true, false, patience) == 1);
    assert(ranks[2].vote(true, false, patience) == 1);
    assert(ranks[2].vote(false, false, patience) == 0);
    assert(ranks[2].vote(true, false, patience) == 1);

    assert(ranks[3].vote(true, true, patience) == 2);
    assert(ranks[3].vote(false, true, patience) == 0);
    assert(ranks[3].vote(true, false, patience) == 1);
    std::cout << "two_groups=pass bounded_single_group=pass reset=pass urgent_head=pass\n";
}
