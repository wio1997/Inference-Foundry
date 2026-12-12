# Cold 64K sequence-length readback on Ascend 910C

On one standby host, the native reference and slot-readback candidate used DeepSeek-V4.1-Flash-1017 W8A8, 65,536 input tokens, 1,024 output tokens and concurrency 16. The reference and candidate match all 32 frozen formal requests, including the first 16. The 16 warmup and 32 formal requests passed the input and compilation gates. Both arms produced the same fixed-answer receipt.

| Formal metric | Native reference | Slot readback |
| --- | ---: | ---: |
| Output TPS | 331.6466 | 331.7499 |
| Mean TTFT (s) | 10.335 | 10.967 |
| P99 TTFT (s) | 21.641 | 24.158 |
| Mean TPOT (ms) | 33.505 | 34.078 |
| P99 TPOT (ms) | 64.596 | 65.036 |

The sampled formal interval contained 9,532 rank-local copies with the global event already ready and 196 unknown-slot fallbacks. No copy with a pending global event appeared between the first and last in-window records on each rank. These counts omit unlogged boundaries and count rank calls. The matching warmups produced 372.8957 and 366.6931 TPS, with 4,228 ready copies and 48 unknown-slot fallbacks on the candidate. The mixed prefill/decode interval increased by 9.051 seconds while the streaming-only interval shrank by 9.316 seconds. This comparison cannot assign either interval change to an individual readback.

The two services used matching copies of the five sources covered by the static provenance audit. In those sources, scheduler invalidation precedes the worker, the relay scatter uses active request slots, and graph padding uses slot zero. The original device-side fence is intact. The standby candidate is not selected for the main Cold 64K configuration.

- [Formal comparison](c64-slot-seq-readback-formal.json)
- [Warmup comparison](c64-slot-seq-readback-warmup.json)
- [Static source provenance](c256-slot-readback-writer-sources.json)
