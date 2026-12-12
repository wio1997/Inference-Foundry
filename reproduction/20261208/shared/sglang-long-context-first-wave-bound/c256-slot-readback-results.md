# Cold 256K sequence-length readback on Ascend 910C

The primary-host candidate used the selected two-wave configuration with opt-in slot readback. Both arms ran DeepSeek-V4.1-Flash-1017 W8A8, 262,144 input tokens, 1,024 output tokens and concurrency 16. The 16 warmup and 32 formal requests matched their frozen inputs. The first candidate formal attempt generated 24 `alloc_extend_kernel` cache files or metadata entries and was excluded. The accepted warmup and formal windows recorded no compilation activity. Both runs produced the same fixed-answer receipt for 16 cases and two controls. The candidate formal runner and comparison controller exited 0.

| Formal metric | Selected two-wave | Slot readback | Acceptance threshold |
| --- | ---: | ---: | ---: |
| Output TPS | 185.1967 | 149.3552 | ≥164.2438 |
| Mean TTFT (s) | 34.408 | 33.403 | ≤32.316 |
| P99 TTFT (s) | 66.197 | 65.540 | ≤69.721 |
| Mean TPOT (ms) | 51.237 | 66.795 | ≤57.267 |
| P99 TPOT (ms) | 101.059 | 144.376 | ≤104.200 |

The sampled formal rank-local interval contained 956 copies whose global event was still pending after slot readback, 8,588 copies whose global event was ready, and 184 unknown-slot fallbacks. These counts omit unlogged boundaries. In the stable warmup the candidate logged 1,460 pending copies and scored 200.2880 TPS against 196.8049. The formal score dropped by 19.35%. Mixed prefill/decode took 38.656 seconds longer and streaming-only took 3.708 seconds longer. Initial and refill requests gained 0.418 and 1.593 seconds in mean TTFT, while mean post-first-token latency increased by 13.504 and 18.328 seconds. The comparison measures the end-to-end outcome of the candidate, including different output trajectories and scheduler timing.

The primary-host two-wave arm remains selected. Four tiers still pass 7 of 20 checks. The observed pending-event copies establish where the branch executed. Further improvement requires a smaller first-wave TTFT and retention of the selected decode metrics.

- [Formal comparison](c256-slot-seq-readback-formal.json)
- [Warmup comparison](c256-slot-seq-readback-warmup.json)
- [Initial and refill cohorts](c256-slot-seq-readback-cohorts.json)
- [Frozen thresholds](c256-slot-seq-readback-target-check.json)
