# Akane 7S8A · Runtime baseline on M3 Pro

**PASS WITH LIMITATIONS for measurement. Production reliability still has ISSUES.** One protected automatic request took **80.187 s** from HTTP client start to observed continuation. Qwen generation occupied 65.138 s, including 54.171 s through the private phase. The next conversation turn worked. Gemma reused 789 of 845 prompt positions on a warm follow-up and produced its first HTTP delta in 0.471 s. A separate long input exceeded the context budget. No overlap was attempted or qualified.

**No production change.** Start main `4e7f8efba590f8ada831cb493ff7c489962ec064`, after evidence `615b25b`. Idle checkpoint `8a5da4d`, final measurement checkpoint `8377f8181830f1751b029540dddbee1dd683328b`. The closing documentation commit is its direct child, identifiable with `git log -1 --format=%H -- docs/STEP7S8A_RUNTIME_BASELINE_HANDOFF.md`. App tree `59416aaae3698016f091f27eed3331a9f0b9e12b` throughout, 37 tracked Python files. Local only.

The [progress record](STEP7S8A_PROGRESS.md) has workspace fingerprints and interruptions. Both staged UI files, eight working paths, 6,329 untracked paths, 34 collapsed ignored entries and H's 13 asset and 189 mouth checksum rows were preserved. No UI, art, website, personal conversation, credential, preference, storage location, character, conversation or Celestial resource edits. No personal transcript reads. All weighted work used fresh tracked exports with the existing model files linked and synthetic temporary profiles. No dependency changes, cache flushes, background app management or OS changes.

## Evidence and scope

Use the [protocol, exact commands and field definitions](step7s8a/README.md) and [report script](step7s8a/report.py) with the original ledgers. Each row below refers to one of these runs on December 18 local time, December 19 UTC.

| Key | Ledger and workload | Scope |
| --- | --- | --- |
| I | [Idle](step7s8a/idle.jsonl) | Fresh interpreter, imports, bound loopback server, synthetic store and scheduler without weights |
| W | [Worker](step7s8a/worker.jsonl) | G4 press and Juniper fee fixtures on one Qwen through C's guarded scheduler. G4 supplies real host authorization and committed origins, with controlled delegation |
| A | [Application](step7s8a/application.jsonl) | G6 B seating, unforced automatic decision, protected handoff, follow-up and ordinary controls. A1 initial Gemma, A2 Qwen, A3 restored Gemma |
| L | [Bounded long](step7s8a/remaining.jsonl) | Separate fresh Gemma, 138 boxes, later fixture setup interruption |
| P | [Press delivery](step7s8a/receipt.jsonl) | Fresh Gemma, S7A validated synthetic receipt, warm idle and cold store reopening |

One sample per workload. Model-cold means no live owner, with unknown disk and file cache warmth. Restoration is cold construction in a warm process. No repeated selection for favorable results. Observers wrapped calls in the export, recorded filtered allocation messages and timed actual evaluations without altering native arguments except evaluation seeds. A 100 ms process sampler, checkpoint queries, existing guard subprocesses, Python callbacks and ledger writes all cost time. No subtraction or instantaneous peak claim. Repeated policy checks can share readings. No profiling of unrelated app contents. One early RSS-only snapshot had largest background processes of 889.6, 591.9 and 445.2 MiB. Their resident pages may overlap.

## Hardware, backend and frozen settings

[Inventory and SHA-256](step7s8a/inventory.txt) and [effective settings](step7s8a/config.json) identify Mac15,6, Apple M3 Pro, six performance and six efficiency cores, 18 GPU cores, 18 GiB unified, macOS 27.2.1 build 26B131, Metal 4, arm64 Python 3.13.3 and llama-cpp-python 0.3.38. libllama.dylib SHA-256 starts 59bfc5471270. GGML reports 1.0.0 and f5e6915-dirty. A clean llama.cpp source revision and full compiler switches are unavailable. Embedded Metal, NEON, ARM FMA, FP16 VA, INT8 matmul, dot product, Accelerate and repacking reported. Device initialization reported shared buffers, residency sets and bfloat support, with the Metal tensor API disabled. The runtime enumerated MTL0, BLAS and CPU.

[Configuration](../app/config.py) selects AKANE-prefixed environment, bare environment, local override, saved runtime preference for supported keys, then default or derivation. The allowlisted loader found no runtime overrides or preferences for these controls. Local independent models, lazy worker, 60 s idle unload, automatic asynchronous delegation and concurrency **enabled**. No remote worker. Exact paths, sizes of configured contexts, lazy local mode and automatic async operation qualify inferred thinking and the 120 s worker limit. The measured export explicitly selects protected sequential mode as in H, disables timing display and isolates storage. Automatic delegation stayed on. No saved preference changed.

| Setting | Gemma L1 | Qwen L2 |
| --- | --- | --- |
| Actual file | gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf | Qwen3.5-9B-Q4_K_M.gguf |
| Bytes, decimal GB, binary MiB | 4,215,695,776 · 4.216 · 4,020.40 | 5,680,522,464 · 5.681 · 5,417.37 |
| GGUF architecture, file type, quantization version | gemma4, 2, 2 | qwen35, 15, 2 |
| Context, thinking | 4,096 off | 2,048 on |
| Temperature, top-k, top-p, min-p, repetition | 0.8 / 40 / 0.95 / 0.05 / 1.05 | 1 / 20 / 0.95 / 0 / 1, presence 1.5 |
| Reservations and seed | 256 ordinary, 64 acknowledgment, 384 synthesis, seed 320 | 1,024 private including boundary, 256 final, 72 s private, 120 s execution, seed 84121 |

Both use mmap, all-layer GPU request −1, KQV and operation offload, flash attention, Q8_0 K and V, batch 512, microbatch 256 and six threads for generation and batch. The binding exposes layer count, split mode, main GPU, tensor split, CPU threads, mmap/mlock, KQV, operation offload, flash, SWA and K/V types. The adapter requires Metal. Logs confirm flash enabled, Q8_0 and offload of 43/43 and 33/33 including output. No CPU-only or alternative cache qualification. Gemma metadata advertises temperature 1 and top-k 64. The [adapter](../app/ai/inference/model.py) supplies the values above. The QAT file label does not imply a single tensor type. Backend messages include Q4_0 and Q4_K embedding examples across the two files.

## Process and host memory

I measured RSS / physical footprint in MiB. The Python sample with minimal observer imports was 17.75 / 9.25, remaining observer imports 29.81 / 18.52, session import 35.77 / 24.38, server import 56.52 / 43.03 and headless including fixtures 58.77 / 45.28. Binding import 78.39 / 57.55. Device discovery and preflight by the before checkpoint reached 156.00 / 168.88 including observer and backend threads. The latter also includes binding initialization, so no isolated Metal cost.

Application creation 156.02 / 168.89, bound server 156.25 / 169.13, store and empty session 156.28 / 169.16, scheduler unchanged to shown precision. Descriptors went 10 → 11 → 15 → 15. Native threads stayed 38 including two Python threads, as scheduler workers start on demand. ASGI lifespan starts Gemma, so full serving overhead cannot be isolated from weights. A listening had 19 descriptors and ten native threads. No popup launched. The export lacks private artwork and the normal client would add GUI and WebKit processes. Popup overhead and visual behavior remain unmeasured.

**Observed ownership intervals.** Process pairs are RSS / footprint MiB. Peak combines process polls and event checkpoints by component. Host pool and pageouts in MiB from guard samples. End is immediately after close. Times are constructor / release in seconds. Columns are independent measurements.

| Run | After weights | After context | Peak pair | End pair | VM entry → minimum (drop) | Min OS % | Pageout growth | Times |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| A1 | 4199 / 198 | 4176 / 331 | 4337 / 496 | 219 / 218 | 12777 → 8896 (3881) | 50 | 0.578 | 2.928 / 0.097 |
| A2 | 4181 / 157 | 4011 / 249 | 4792 / 385 | 215 / 286 | 12400 → 6380 (6020) | 35 | 1.672 | 3.029 / 0.051 |
| A3 | 3977 / 222 | 3323 / 353 | 4035 / 499 | 234 / 197 | 12404 → 8909 (3495) | 50 | 1.031 | 1.871 / 0.104 |
| W | 5657 / 132 | 5746 / 221 | 5810 / 399 | 221 / 215 | 13114 → 7332 (5782) | 41 | 0.047 | 1.171 / 0.065 |
| L | 4208 / 197 | 4342 / 331 | 4433 / 493 | 279 / 219 | 12681 → 9515 (3166) | 53 | 0.031 | 1.960 / 0.100 |
| P | 4231 / 198 | 4365 / 332 | 4463 / 470 | 282 / 120 | 12659 → 9577 (3082) | 54 | 0 | 1.227 / 0.105 |

All observed pressure codes were 1 and swap remained 750.44 MiB used, zero growth. I headless began with 3,999.594 MiB cumulative pageouts. A admission to no holders saw 568,254 host page-ins of 16 KiB and 3.281 MiB pageout growth. Compressor physical occupancy rose from 2,570.25 to 2,773.45 MiB, reaching 2,944.73 MiB at listening. This is host activity. A1 pool fell 2,560 MiB by weights and 3,109 by context. A2 fell 4,802 then 5,408. In W those drops were 4,888 and 5,263. A2's RSS peak occurred during construction, then settled around 4,066 MiB at worker stop. Virtual size in A rose from roughly 477,630 to 484,837 MiB, illustrating the difference between address space and physical RAM.

Warm idle after at least one second measured P 4,462.5 / 397.3 and W 5,704.8 / 314.1. After shutdown and a two-second wait P was 281.7 / 113.6 and W 221.8 / 215.2. A's pool recovered from 11,419 at shutdown to 12,856 MiB with 233.8 / 117.6 left in process. Every run returned to one Python thread, ten descriptors and no GGUF holders. Weighted runs retained five or six native threads. Closed models, released slots and residual process memory can coexist. No repeated-growth test, mapping-level residency, complete Metal attribution or proof of a leak.

## Allocation accounting and scale

Backend reports in construction_end, metadata in owner. **Mapped model spans** total 1,872 CPU and 2,493.34 Metal MiB for Gemma, 545.62 CPU and 4,861.28 Metal MiB for Qwen, within each buffer class. Gemma's spans would exceed file length if treated as disjoint. Physical weight residency is unknown. No summing spans with RSS, Metal allocation messages, system pool changes or footprint. [Metric definitions](step7s8a/README.md) cover overlap, host counters and units.

| Persistent context component, MiB | Gemma | Qwen |
| --- | ---: | ---: |
| Attention K + V | 34 global + 85 local | 34 global |
| Recurrent state | None reported | 50.25 f32 (2.25 R + 48 S) |
| Rotation buffers | 4.06 and 5.31 | 2.12 |
| Reserved compute Metal / CPU | 284.51 / 28.52 | 259.51 / 17.01 |
| CPU output | 1.00 | 0.95 |

Gemma has 42 blocks, eight query and two KV heads, 18 shared KV layers, 512-token local attention. The backend allocates four global layers with 512-wide K and V heads and 20 local with 256-wide heads, both with **4,096 cells**. Qwen has 32 blocks, 16 query and four KV heads, 256-wide K and V, full attention every fourth layer. Eight layers cache attention. The remaining 24 use recurrent state, with one sequence slot, SSM inner size 4,096, state size 128, 16 groups and convolution kernel 4. Training contexts 131,072 and 262,144 do not establish usable device capacity.

**Projections in MiB for K/V plus recurrent state only.** Scale the observed backend pools by cells at fixed Q8_0. Ranges use alternative allocation assumptions, not confidence intervals. Qwen lower keeps fixed single-slot state, upper stress bound scales the whole state with capacity, unsupported by current single-slot evidence. Gemma lower caps the local allocation at today's 85 MiB, upper retains current full-window allocation behavior.

| Context | Gemma | Qwen |
| --- | --- | --- |
| 2,048 | — | 84.25 observed |
| 4,096 | 119 observed | 118.25–168.5, likely 68 + 50.25 |
| 8,192 | 153–238, full-cell estimate 238 | 186.25–337, likely 136 + 50.25 |

Validate all larger rows in C. Compute and output buffers excluded. llama.cpp reserves graph workspace during context creation. Akane chooses input limits, batch, microbatch, placement and cache types. Batch bounds submitted tokens, microbatch bounds physical chunks, flash changes attention workspace, and context controls cache and graph dimensions. CPU plus Metal reservations are material relative to KV, hundreds of MiB versus tens, but one configuration cannot identify the marginal cost of 512/256. Actual scratch peaks and graph splits unavailable. The binding also reserves a virtual float32 scores array sized by batch and vocabulary with logits_all false. Do not count it as resident. No allocation or speedup inferred from batch reduction.

## Inference results

All 13 sampled generations stopped normally. The failed input had no generation. Prompt lists rendered / evaluated / reused positions. Prefill gives backend seconds and positions per second. First gives native sample / first HTTP delta seconds, from stream start and client request respectively. Total gives native / application seconds. Sample counts include routing and stop positions. Public counts use the binding tokenizer. Decode is Akane's effective sampled tokens/s after the first position. Very short runs are noisy.

| Gemma workload | Prompt | Prefill | First | Sampled / public | Decode | Total | Write ms |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| A1 B decision | 857/857/0 | 1.021 · 838 | 1.188 / — | 2 / 0 | 19.4 | 1.240 / see ack | — |
| A1 acknowledgment | 686/686/0 | 0.797 · 861 | 0.822 / 5.400 | 27 / 15 | 9.7 | 3.489 / 5.402 | 1.59 |
| A3 synthesis | 1316/1316/0 | 1.578 · 833 | 1.580 / buffered | 22 / 21 | 26.5 | 2.373 / 80.187 from B | 1.51 |
| A3 restored follow-up | 1004/1004/0 | 1.096 · 916 | 1.120 / 2.027 | 4 / 1 | 9.0 | 1.452 / 2.056 | 0.87 |
| A3 watercolor | 796/796/0 | 0.862 · 923 | 0.886 / 1.514 | 36 / 33 | 23.1 | 2.401 / 2.759 | 1.51 |
| A3 same conversation | 845/56/789 | 0.090 · 619 | 0.114 / 0.471 | 11 / 8 | 29.1 | 0.458 / 0.922 | 1.37 |
| A3 file extension | 887/887/0 | 0.946 · 938 | 1.100 / 1.481 | 31 / 28 | 31.2 | 2.061 / 2.370 | 1.57 |
| A3 medium boxes | 2202/2202/0 | 2.385 · 923 | 2.412 / 2.725 | 18 / 15 | 26.4 | 3.055 / 3.297 | 1.40 |
| L bounded boxes | 2888/2888/0 | 3.193 · 904 | 3.312 / 3.661 | 17 / 14 | 25.8 | 3.932 / 4.214 | 1.39 |
| P validated press | 1185/1185/0 | 1.335 · 887 | 1.337 / buffered | 26 / 25 | 26.4 | 2.285 / 2.545 host | 1.44 |

First text in the warm conversation was 0.189 s into generation. The HTTP difference includes request preparation and buffering. The acknowledgment had native text at 0.822 s but reached the client after commit. A3 returned the watercolor, explained an extension and correctly counted Box 71. L answered five blue and three red for Box 137. The [vocabulary probe](step7s8a/counts.txt) confirmed the 202-box input alone uses 3,134 positions. Even empty history requires 3,912 rendered plus 256 reserved, 72 over capacity. A recorded failure after 0.269 s with zero deltas. The 72-box prompt used 1,860 positions in isolation versus 2,202 in A3. Context selection matters.

Gemma reuses a verified contiguous token prefix within the same profile, session and creation scope, preserving at least the final evaluation. Compatible dialogue requires matching grammar and reserve. A change in format may permit only the verified static prefix. Reset, missing positions, mismatched scope, failed trimming or owner replacement discard reuse. No prefix was reused for the separate acknowledgment, synthesis or Qwen tasks. The observed warm pair has different outputs, so the latency difference is not a controlled estimate of cache savings.

| Qwen workload | Bare task / fitted | First native s | Through private s | Transition ms | Final s | Private / final | Decode | Native s |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| W press, first | 50 / 243 | 0.832 | 52.425 | 4.05 | 4.426 | 1023 / 41 | 18.99 | 56.851 |
| W Juniper fee, warm | 46 / 479 | 1.592 | 53.506 | 2.98 | 4.539 | 1023 / 39 | 18.81 | 58.045 |
| A2 B seating, lazy | 79 / 272 | 0.942 | 54.171 | 3.88 | 10.967 | 1023 / 97 | 17.45 | 65.138 |

All authorized tasks fit without reducing allowances. No deadline or cancellation. **All three used the application budget boundary**, so no evidence of natural private completion. Through-private includes prefill and transition. First final draws followed second generate by 115, 134 and 118 ms. Schema, normal stop and result validation passed. W job totals 57.479 and 58.488 s. Worker fits 3.047 and 2.574 ms, validation 0.056–0.074 ms. A2 fit 3.106 ms. Private tokens stayed internal.

A2 backend reported 273 prompt positions / 1.025 s, 266/s, versus 272 submitted. Treat as whole-call backend accounting, including possible boundary work. W lacks native deltas. Its Python eval returned in 0.015 and 0.820 s. Metal work can complete later. Through first draw gives conservative effective input rates of about 292 and 301 positions/s. These are not pure prefill measurements. No public Qwen stream.

W press gave the correct $69, $75, $3 and $6. Juniper correctly rejected both rooms and gave Ash $67, $2 over. It omitted Elm $47 and $18 under. A2 selected Pine at $93 with $7 spare, rejected Oak at $103 and Cedar on capacity, omitting Cedar's $72 total. Gemma's continuation gave Pine $93 and margin $7, omitting the rejected totals. No sign reversal on this sample. The older J04 failure stands.

## Protected automatic waterfall

A only. Endpoints in seconds relative to request at t=7.906709. Costs overlap where nested. Request, source user turn, job, profile, session, incarnation, exact text and authorized quote matched. Decision, acknowledgment and worker prompt hashes matched the [H retry](step7s6h/retry.jsonl). No forced route. Dispatch paused through the acknowledgment checks as in the qualification fixture.

| End s | Milestone | Measured interval |
| ---: | --- | --- |
| 0.379 | Context ready, first stream starts | 1.625 ms assembly and 21.346 ms automatic fit within request startup |
| 1.620 | Delegation decision | 1.240 s native, reservation at 1.623 |
| 5.396 | Acknowledgment generated | Started 1.906, ran 3.489 s |
| 5.398 | Durable acknowledgment then queue publication | 1.591 ms append, 0.053 ms publish |
| 5.403 | HTTP response and authorization verified, dispatch resumed | First client delta 5.400 |
| 5.943 | Gemma closed | Release started 5.846, took 97 ms |
| 6.235 | Qwen admitted, construction begins | 292 ms after close including holder and pool checks, no isolated reclamation timer |
| 9.491 | Lazy acquire returned | 3.386 s acquire including 3.029 s constructor. About 130 ms inside acquire before constructor |
| 9.496 | Worker fitted and generation starts | First native sample at 10.438 |
| 63.667 | Private phase ends | 54.171 s including prefill, budget close and transition |
| 74.635 | Final JSON and validation | 10.967 s final. Parse 0.063 ms, validation 0.019 ms |
| 74.865 | Qwen closed | Release started 74.814, took 51 ms |
| 77.275 | Gemma restored | 2.410 s including 244 ms to constructor, 1.871 s construction and installation checks |
| 77.277 | Archive then ready | 0.116 ms validation, 1.388 ms archive, scheduler finish 1.684 ms inclusive |
| 77.532 | Pin and revalidate | One pin, first check 1.000 ms |
| 80.183 | Buffered synthesis complete | Started 77.810, ran 2.373 s |
| 80.187 | Continuation visible, consumed once | Second check 0.901 ms, commit 1.507 ms, consumption 0.026 ms |

A returned “Moss” on the next ordinary turn. No dual owner, stale delivery or duplicate commit observed. The observer later asserted on the empty long response and closed its temporary profile **before A's cold reopen**. L subsequently measured the bounded prompt, then stopped on private directory permission enforcement for a copied fixture. Both failures are preserved. P created private fixture files, verified one outstanding receipt, synthesized the correct press answer and reopened after shutdown with one continuation, one receipt and zero pending. The application's separate synthetic pair and approved quote also reopened. P verifies that path independently. It cannot establish A's restart state. No repeat journey.

## Admission and recovery

[Resources](../app/ai/inference/resources.py), [session](../app/session.py), [scheduler](../app/ai/reasoning/scheduler.py) and [executor](../app/ai/reasoning/reasoning.py) govern the measured path.

* The matched M3 Pro and file/context tuples use 5,632 MiB Gemma and 7,680 MiB Qwen allowances, plus 1,536 MiB reserve. Entry floors 7,168 and 9,216 MiB. The nominal pair is 14,848 MiB, 14.5 GiB. Mismatched host or artifact uses the larger of the role allowance and file bytes plus 1 GiB. Older 7S4 floors and legacy non-policy checks do not govern these runs.
* Cold construction requires exclusive holder check, pressure 1, availability at least 10%, swap growth at most zero and pageouts at most 8 MiB relative to baseline. Invalid readings and pageout resets fail closed. Entry repeats at model parameters. After weights require 512 MiB plus reserve. Context and normal running checks require reserve. The 512 is inside the cold estimate. It is not an extra entry charge or a measured transient peak.
* Monitor waits 0.4 s between checks plus read cost. Construction has a 20 s deadline and progress, abort and assignment checkpoints. Explicit allocations skip the legacy unconditional quiet interval. Only parked-worker and restoring loads wait on capacity for up to 1.5 s at 0.1 s intervals. Scheduler holds ownership through unwind. A cold-start exception other than cancellation sets 60 s worker cooldown.
* Resident worker retains pressure 1 and 0/8 MiB limits. Resident foreground permits 1 or 2 and 32/32 MiB growth, same percentage and reserve. Warning 2 requests foreground reclaim in overlap. Other pressure values, including critical 4, fail. Reclaim can cancel an active worker or evict a ready one and wait up to 2 s before rechecking. Running guard failure signals native_resource_guard. Worker checks again at exit. The first cancellation cause is retained. No monitored counter override.
* Sequential dispatch parks foreground within 20 s, closes, detaches and checks holders before lending the slot. Worker unload precedes restoration even on unwind. Restoration checks Qwen holders, exact Gemma context and safe installation. Failed restore defers retry for at least 5 s until an eligible later request outside shutdown/reset. Release failure blocks transfer. Detached queue limit 24 s, execution budget 120 s after lazy acquisition. No retries here.
* Overlap requires independent local lazy owners, enabled concurrency, backend capability and contexts at most 4096/2048. Each retains an exclusive native execution slot. Cold overlap checks incremental Qwen entry **while Gemma is resident**. It does not simply test 14.5 GiB at startup. Paired work retains a baseline, checks idle health about every second and unloads after 60 s idle or on pressure. Protected sequential is a separately selected policy. No proof of automatic fallback from a rejected pair.

**Concurrency unqualified.** A1 began 2,071 MiB below the nominal pair. Listening pool 9,713 MiB could cover the incremental floor by 497 MiB, yet A1 dipped to 8,896, 320 below that floor. No simultaneous admission decision was made. Standalone declines of 3,082–3,881 MiB for Gemma and 5,782–6,020 for Qwen are below the policy estimates here. Their scale makes overlap conceivable, but file cache replacement, compressor growth, simultaneous scratch and macOS demand are correlated. A2's roughly 4,792 MiB peak RSS versus W's 5,810 for the same weights demonstrates why adding RSS would mislead. The local 7S4 foreground responsiveness handoff (untracked) observed a 5,252 MiB Gemma pool decline. [G6](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) and [H](STEP7S6H_FINAL_ARCHITECTURE_HANDOFF.md) saw real pressure stops even sequentially. Current evidence cannot clear initialization peaks, swap risk, shared bandwidth or GPU queue contention. No threshold reduction warranted.

## L3 and bottleneck ranking

I used eight initial exchanges and three additional appends. Median wall ms for three probes were 0.211 session load, 0.187 transcript, 0.081 empty approved list, 0.189 read within lock, 0.304 segment capture protecting recent exchanges and 0.199 JSON dump. Eleven appends had median 0.683 ms, 0.671 thread CPU. Six file and directory fsyncs ranged 0.002–0.056 ms. File-system call latency is not isolated device service time. No compaction generation. Lock measurement covers the read section only.

A's seven context assemblies had median 10.63 ms and maximum 333.14 ms on the restored follow-up, including 200.33 ms thread CPU. That spike deserves separate tracing. Historical evidence median 1.22 ms, prior exchanges 0.84 ms, relevant groups 0.37 ms with one 24.70 ms call, archive reads including misses 0.114 ms. Automatic fitting median 6.56 ms and max 21.35. Tokenization across 39 calls including diagnostic recounts peaked at 15.77 ms. End-to-end response minus native time includes guard, transport, scheduling and fitting. It cannot all be attributed to HTTP or retrieval.

1. **Memory** is dominated by multi-GiB model mappings and host residency changes. Avoiding a second live model already removes that overlap in sequential mode. Next are reserved graph buffers, about 313 and 277 MiB by reported class sums. Even halving those reservations would change roughly 157 and 138 MiB on paper. KV follows at 119 and 34 MiB. Halving KV alone would change about 60 and 17 MiB, leaving Qwen recurrent state. These are allocation scenarios, not achievable savings. Initialization transients remain unresolved. Admission allowances allocate no memory.
2. **Ordinary latency** varies with prompt and output. L spent 3.193 of 4.214 s in reported prompt evaluation. Avoiding half that work at unchanged rate would save at most about 1.6 s there. Watercolor spent 1.515 s after its first draw, so decode dominated that reply. Warm native time was only 0.458 s and the remaining application interval was 0.464 s. Prefix reuse and the occasional assembly spike matter more there than millisecond writes.
3. **Delegated latency** is chiefly the private phase at 67.6% of B, then final generation at 13.7%. At fixed work a hypothetical doubling of private-phase rate could save at most about 27 s. Eliminating worker acquisition and restoration entirely bounds their combined benefit at 5.80 s before contention. Acknowledgment took 3.49 s native, synthesis 2.37 s, decision 1.24 s. Both closes totaled 0.15 s. Optimizing archive, commit or queue publication alone could recover only milliseconds here. No recommendation to truncate reasoning.

## Apple Neural Engine inventory

The installed backend enumerated no ANE device or GGUF-to-ANE execution path. No coremltools in this interpreter. The installed build demonstrates Metal and CPU support only. Apple's [conversion workflow](https://apple.github.io/coremltools/docs-guides/source/load-and-convert-model.html) starts from supported framework models such as PyTorch or TensorFlow. No documented direct path for these two GGUF files was established. A Core ML experiment would require a separate model representation and runtime integration. [MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits?language=objc) permits CPU plus Neural Engine with GPU excluded. It does not guarantee every operation runs on ANE.

Apple documents [stateful KV caching](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html). Gemma requires shared and mixed-window attention and per-layer inputs. Qwen needs recurrent updates alongside global attention. Operator coverage, placement, state layout, numerical fidelity and quantization equivalence are unverified for each. Moving work could reduce GPU contention if placement succeeds. A duplicate compiled model, conversion buffers or CPU fallback could increase unified memory use. No separate ANE weight memory assumed. No conversion, installation or implementation.

## Verification and verdicts

[Regression results and reference hashes](step7s8a/regression.txt) matched 332 tracked tests with 215 subtests and 1,070 maintained with 464 subtests, 17 frontend tests, 46/38/50 ordered B/D/F rows excluding top-level millisecond timings, nine G.3 tests and fixed fits 1,530/1,535, 20 durable byte rows and C/F vocabulary freezes. No reference regeneration. Tests cover current-user, profile and session authority, default and disabled delegation, scheduler and lease exclusivity, cancellation, startup unwind, admission rejection, deferred recovery, approved memory, delivery and shutdown. Unsafe paths were deterministic tests only this phase. The postrun ledger check initially assumed every historical line had an event field. Filtering event rows fixed the comparison. All ledgers parsed, input counts reconciled and the A event order and first three hashes matched expectations.

| Area | Verdict | Evidence boundary |
| --- | --- | --- |
| Hardware and software inventory | PASS WITH LIMITATIONS | Installed binaries identified, exact clean upstream SHA unavailable |
| Measurement methodology | PASS WITH LIMITATIONS | Small sample, instrumented, two interrupted controls |
| Gemma residency | PASS | Guarded loads, restoration, idle and release observed |
| Gemma inference performance | PASS WITH LIMITATIONS | Real direct and delegated paths, one oversized rejection |
| Qwen residency | PASS | Cold, warm, lazy, idle and release observed |
| Qwen inference performance | PASS WITH LIMITATIONS | Three valid results, budget boundaries, W prefill timing limited |
| KV-cache accounting | PASS WITH LIMITATIONS | Actual pools measured, scale projected |
| Compute-buffer accounting | PASS WITH LIMITATIONS | Reserved sizes known, transient high water unavailable |
| Protected sequential execution | PASS WITH LIMITATIONS | B completed and consumed once, same-store cold reopen missing |
| Concurrent residency feasibility | ISSUES | Entry margin crossed zero, overlap unqualified |
| Native lifecycle and recovery | PASS WITH LIMITATIONS | Normal weighted transitions, failure recovery deterministic |
| Preliminary ANE feasibility | PASS WITH LIMITATIONS | No direct installed path, conversion feasibility open |
| L3 overhead characterization | PASS WITH LIMITATIONS | Small profiles and one assembly spike |
| Engineering regression | PASS | Maintained, tracked and reference checks passed |
| Overall 7S8A | PASS WITH LIMITATIONS | Diagnostic baseline complete, no daily-use or concurrent qualification |

## Roadmap and exact next action

Keep [7S5 issues](STEP7S5_ISSUES.md) including T05 and J04. 7S6 remains complete. 7S7A and B remain ISSUES after six alternatives, with remaining personality work suspended.

**Next, only on authorization for 7S8B**, start with a no-load replay of A1/A2/A3 and W guard readings against unchanged policy. Compare time below each incremental entry floor, pressure, swap, pageouts and paired host conditions. Treat monitor gaps as unknown. Then collect independent cold and warm intervals across naturally different healthy starting pools. Include entry, model_params, weights, context, first draw, stable decode, idle, close and 0.1/0.5/1.5/2 s reclamation. Measure background drift in matched idle intervals. Separate constructor maxima from stable execution and from reclaim lag. Keep rejected attempts in the denominator. Place the next journey's reopen check before unrelated workloads and preserve its synthetic snapshot through verification.

Retain the 1,536 MiB reserve, 10% availability and all current pressure and paging limits. Reject invalid counters, holder uncertainty, low entry margin and aborts. Require verified release, fresh safe restoration entry and successful post-restore work before counting recovery. Replay adverse traces including G6 and H pressure failures and deterministic denial/deferred cases. Seek role-specific upper bounds including variance and safety margin before considering any policy change. Do not target a lower allowance just because separate averages look small.

The roadmap below was updated in 7S8E. The original 7S8A closing commit is `eef7fe6c78546bc57031f22e42f1b62d1b7d8ef1`. Use this reference for the historical handoff now that the roadmap has changed.

| Phase | Experiment after calibration |
| --- | --- |
| 7S8C | Compare Q8_0 with supported F16 reference and, only after backend and quality checks, Q8 K/Q4_0 V. Isolate 512/128 then 256/128 versus 512/256. Measure actual KV, graph workspace and first draw at projected contexts, prefix validity and matched quality. Test longer private budgets separately only with adequate fitted context. |
| 7S8D | **SKIPPED BY USER** |
| 7S8E | Native CPU/Metal execution optimization. [Decision and evidence](STEP7S8E_NATIVE_EXECUTION_HANDOFF.md) |
| 7S8F | Concurrent inference and model residency. Qualify guarded admission, pressure, swap, foreground latency, cancellation and sequential fallback. |
| 7S8G | Memory and retrieval optimization. Trace assembly outliers, retrieval and lock costs on larger stores. Preserve authority and byte integrity. |
| 7S8H | Sustained runtime qualification. Check recovery, cleanup, quality and headroom for future speech across long sessions. |

After 7S8H return to 7S7 and resume 7S7C Celestial identity, conversational configuration and sampling, D memory attribution, routing and analytical synthesis, E integrated qualification. Then Phase 8 speech, interruptible duplex and expressive avatar integration, 7C authorized tools and 9 perception and autonomy. **Stop at 7S8A.**
