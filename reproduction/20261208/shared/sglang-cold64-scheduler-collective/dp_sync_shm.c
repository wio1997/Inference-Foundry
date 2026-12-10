#define _GNU_SOURCE

#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "Process-shared atomics must be lock free");
_Static_assert(sizeof(_Atomic uint32_t) == sizeof(uint32_t), "Futex word must have 32 bits");

struct exchange {
    _Alignas(64) _Atomic uint32_t generation;
    _Atomic uint32_t arrived;
    _Atomic uint32_t failed;
    uint32_t ranks;
    uint32_t width;
    _Alignas(64) int64_t rows[];
};

size_t dp_sync_shm_size(uint32_t ranks, uint32_t width) {
    if (!ranks || !width || (size_t)ranks > (SIZE_MAX - sizeof(struct exchange)) / sizeof(int64_t) / width)
        return 0;
    return sizeof(struct exchange) + (size_t)ranks * width * sizeof(int64_t);
}

int dp_sync_shm_init(void *memory, size_t size, uint32_t ranks, uint32_t width) {
    const size_t required = dp_sync_shm_size(ranks, width);
    if (!memory || !required || size != required)
        return EINVAL;
    struct exchange *state = memory;
    memset(state, 0, required);
    atomic_init(&state->generation, 0);
    atomic_init(&state->arrived, 0);
    atomic_init(&state->failed, 0);
    state->ranks = ranks;
    state->width = width;
    return 0;
}

static void wake_waiters(struct exchange *state) {
    syscall(SYS_futex, &state->generation, FUTEX_WAKE, INT_MAX, NULL, NULL, 0);
}

static int abort_exchange(struct exchange *state, int error) {
    atomic_store_explicit(&state->failed, 1, memory_order_release);
    atomic_fetch_add_explicit(&state->generation, 1, memory_order_release);
    wake_waiters(state);
    return error;
}

static int synchronize(struct exchange *state, const struct timespec *deadline) {
    if (atomic_load_explicit(&state->failed, memory_order_acquire))
        return ECANCELED;
    const uint32_t generation = atomic_load_explicit(&state->generation, memory_order_acquire);
    const uint32_t prior = atomic_fetch_add_explicit(&state->arrived, 1, memory_order_acq_rel);
    if (prior == state->ranks - 1) {
        atomic_store_explicit(&state->arrived, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&state->generation, 1, memory_order_release);
        wake_waiters(state);
    } else {
        while (atomic_load_explicit(&state->generation, memory_order_acquire) == generation &&
               !atomic_load_explicit(&state->failed, memory_order_acquire)) {
            if (syscall(SYS_futex, &state->generation, FUTEX_WAIT_BITSET, generation,
                        deadline, NULL, FUTEX_BITSET_MATCH_ANY) == -1) {
                const int error = errno;
                if (error != EAGAIN && error != EINTR &&
                    atomic_load_explicit(&state->generation, memory_order_acquire) == generation)
                    return abort_exchange(state, error);
            }
        }
    }
    return atomic_load_explicit(&state->failed, memory_order_acquire) ? ECANCELED : 0;
}

int dp_sync_shm_exchange(void *memory, uint32_t rank, const int64_t *input, int64_t *output,
                         uint32_t wait_milliseconds) {
    struct exchange *state = memory;
    if (!state || rank >= state->ranks || !input || !output || !wait_milliseconds)
        return EINVAL;
    if (atomic_load_explicit(&state->failed, memory_order_acquire))
        return ECANCELED;
    struct timespec deadline;
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) == -1)
        return abort_exchange(state, errno);
    deadline.tv_sec += wait_milliseconds / 1000;
    deadline.tv_nsec += (wait_milliseconds % 1000) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_nsec -= 1000000000L;
        ++deadline.tv_sec;
    }

    const size_t row_bytes = (size_t)state->width * sizeof(int64_t);
    memcpy(state->rows + (size_t)rank * state->width, input, row_bytes);
    int status = synchronize(state, &deadline);
    if (status)
        return status;
    memcpy(output, state->rows, row_bytes * state->ranks);
    return synchronize(state, &deadline);
}
