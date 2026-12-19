# Akane 7S8B · Resource admission calibration

**PASS WITH LIMITATIONS · Outcome A. Keep Gemma at 5,632 MiB and Qwen at 7,680 MiB.** No production change. The current policy admitted one complete protected journey and the same store reopened cleanly. The smallest new cold entry cushion was 3,872 MiB. These were healthy starts far from the boundary. The interrupted historical Qwen observation exceeded the allowance, and older worker pressure stops occurred even with substantial pool remaining. Reducing either allowance would rely on unmeasured behavior.

**Production reliability and concurrent inference remain unqualified.** No forced overlap, generated pressure, cache flush, unrelated application termination, sampling change or extra model trial. [Evidence and definitions](step7s8b/README.md) · [Progress](STEP7S8B_PROGRESS.md) · [Restart](STEP7S8B_RESTART.md)

## Scope and checkpoints

Started on main at `eef7fe6c78546bc57031f22e42f1b62d1b7d8ef1`, direct child of A measurement `8377f8181830f1751b029540dddbee1dd683328b`. B checkpoints were `cda164d` replay, `0bf6523` adverse checks, `c52f424` before launch and `79d94fcb0c3b61ef265fa81c93cac646ffb0e083` measured journey and verification. Final handoff commit resolves with `git log -1 --format=%H -- docs/STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md`. Its closing log-only child is recorded by `git log -1 --format=%H -- docs/STEP7S8B_RESTART.md`. App tree throughout **59416aaae3698016f091f27eed3331a9f0b9e12b**.

The starting and post-measurement staged/working diff fingerprints and file inventories matched [A](STEP7S8A_PROGRESS.md). Two staged UI paths, eight working paths including those two, 6,329 untracked and 34 collapsed ignored entries. All 202 local asset manifest checks passed. Only B docs, diagnostic code and evidence scoped for commits. No push. No edits to character, instructions, artwork, Celestial resources, animations, website, credentials, personal data, models, tests or application in the checkout. Measurement used a clean tracked export and private disposable synthetic store.

## Effective baseline for the next phase

A's [effective configuration](step7s8a/config.json) reproduced byte for byte. Mac15,6 Apple M3 Pro, 19,327,352,832 bytes unified memory, llama-cpp-python 0.3.38. See [inventory](step7s8a/inventory.txt), [current evidence](step7s8b/measurements.jsonl) and [verification](step7s8b/verification.txt). Rechecked file names and sizes against A. Used A's artifact identity evidence without rereading the full files for hashing before timing.

| Setting | L1 | L2 |
| --- | --- | --- |
| GGUF | gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf | Qwen3.5-9B-Q4_K_M.gguf |
| Bytes | 4,215,695,776 | 5,680,522,464 |
| Context / thinking | 4,096 / off | 2,048 / on |
| Reservations | 256 ordinary, 64 acknowledgment, 384 synthesis | 1,024 private including boundary, 256 final |
| Temperature / top-k / top-p / min-p / repetition | 0.8 / 40 / 0.95 / 0.05 / 1.05 | 1 / 20 / 0.95 / 0 / 1, presence 1.5 |
| Evaluation seed | 320 | 84121 |
| Actual GPU offload | 43/43 | 33/33 |

Metal MTL0, mmap, n_gpu_layers −1, KQV and operation offload, flash attention, Q8_0 K and V, batch 512, microbatch 256, six inference and six batch threads. Qwen private deadline 72 s, execution deadline 120 s separate from cold acquisition. Production defaults remain independent local, lazy L2, automatic and asynchronous delegation enabled, concurrent when admitted. Only the disposable measurement selected `AKANE_NEXT_L2_CONCURRENT=false`. Routing remained automatic. The observer sets evaluation seeds only. Its test listener startup poll allowed 25 s instead of 5 s. Native deadlines were unchanged.

## Original and final production policy

[Policy snapshot](step7s8b/policy-before.json) · [Owner](../app/ai/inference/resources.py) · [Native boundaries](../app/ai/inference/model.py) · [Application](../app/session.py) · [Settings](../app/config.py) · [Host](../app/ai/host.py) · [Worker](../app/ai/reasoning/reasoning.py) · [Scheduler](../app/ai/reasoning/scheduler.py)

| Matched policy, MiB unless indicated | Before | After |
| --- | ---: | ---: |
| Gemma allocation / entry | 5,632 / 7,168 | 5,632 / 7,168 |
| Qwen allocation / entry | 7,680 / 9,216 | 7,680 / 9,216 |
| Running reserve | 1,536 | 1,536 |
| Remaining cold allowance / floor after weights | 512 / 2,048 | 512 / 2,048 |
| Nominal sum including one reserve | 14,848 | 14,848 |
| Entry / running availability | 10% / 10% | 10% / 10% |
| Cold and resident worker pressure / swap / pageout | 1 / 0 / 8 | 1 / 0 / 8 |
| Resident foreground pressure / swap / pageout | 1 or 2 / 32 / 32 | 1 or 2 / 32 / 32 |
| Cold deadline / capacity wait / failed restore delay / failed lazy load cooldown, s | 20 / 1.5 / 5 / 60 | 20 / 1.5 / 5 / 60 |

- The VM pool counts free, active, inactive and speculative pages. It includes pages still in use. OS availability is a separate signal. Required pool is the greater of the explicit minimum and reserve plus current allocation. Equality passes. Swap and pageout **growth** over the guard baseline must stay at or below each limit. Cold and worker pressure must be normal. Only foreground with no entry and no allocation gets the wider resident envelope.
- Missing or malformed macOS counters fail closed. The policy requires exact integers for current percentage (0–100), pressure and positive pool, finite nonnegative numeric paging counters on both readings and nondecreasing pageouts. Pressure code 0 fails. Swap may decline. Invalid counters, pressure and paging violations stop the path. Low pool raises capacity failure. Low availability is capacity failure only for resident foreground.
- Matched checks use reported CPU string and memory size, then file byte length and requested context per role. No digest, backend, cache type, batch or thread identity check. Unknown or mismatched tuples retain max(default, file size + 1 GiB) per affected role. At these sizes this can equal the matched amount even on another host or larger context. This fallback supplies no assurance for new contexts. No new hardware qualification.
- Current local acquisition checks file holders and the full floor at entry and before model parameters. After weights, 512 MiB **inside** the cold estimate remains above reserve. Context, final and loading monitor checks use reserve. The 14.5 GiB sum is accounting only. Guard monitors wait 0.4 s between reads plus read and scheduling time. Cancellation is cooperative at native checkpoints. Constructor failures unwind before lease release. Resident work checks at start and periodically, with an extra worker exit check. Foreground normally takes a new baseline each turn. Worker and loading guards can overlap in time and cover different windows.
- Protected handoff checks host and worker holders, parks foreground under a 20 s deadline, closes and detaches Gemma, and verifies release before lending the slot. It unloads Qwen before a fresh holder check and exact-context Gemma restore. The holder probe requires lsof exit 1 and empty stdout and stderr. Uncertain access blocks loading. Close failure marks release_failed. Failed restoration defers to a later eligible request after 5 s. Lazy load errors other than cancellation start a 60 s cooldown. No automatic fallback added.
- Explicit allocations skip a generic quiet delay. Parked worker entry and restoration can retry **capacity only** in up to 0.1 s steps within 1.5 s, preserving the first baseline and 20 s load limit. The observer's two-second preflight and conservative preliminary Qwen check are diagnostic. Production checks the actual handoff again. The repeated checks span scheduling, native construction and release. No redundant production check was established.
- Overlap requires the eligible independent local exclusive lazy path, enabled setting, backend support and contexts at most 4096/2048. Cold Qwen is incremental against the live pool with Gemma resident. A warm worker retains its guard baseline. Foreground warning can request background reclaim, with up to 2 s on the capacity path. Idle paired health is checked on roughly one-second waits and normal idle eviction is 60 s. No behavioral change to cancellation, shutdown or default opt-out.

## B1 · Historical replay

[Per-sample replay](step7s8b/replay.jsonl) covers all 686 recorded memory references including idle, duplicate checks, worker reads and delayed snapshots. [Method](step7s8b/replay.py) calls the production checker. A saved guard options but omitted exact baselines. Entry-relative growth within each interval is an approximation across guard windows. The original guards succeeded and replay separately accepted all 427 in-interval checks and six outside. No inference was run for replay.

All memory figures below are MiB. Drops use the entry pool less the minimum guarded pool in each phase. Reserve margin uses the minimum across both. Gap is maximum adjacent guard timestamp difference, including transitions.

| Interval | Cold / resident checks | Entry | Entry margin | Cold drop | Resident drop | Min reserve margin | Gap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 Gemma B | 11 / 10 | 12777 | 5609 | 3109 | 3881 | 7360 | 0.73 |
| A2 Qwen B | 17 / 111 | 12400 | 3184 | 5577 | 6020 | 4844 | 0.65 |
| A3 Gemma restored | 8 / 27 | 12404 | 5236 | 2854 | 3495 | 7373 | 1.08 |
| W Qwen two tasks | 7 / 205 | 13114 | 3898 | 5264 | 5782 | 5796 | 0.65 |
| L Gemma long | 9 / 8 | 12681 | 5513 | 2967 | 3166 | 7979 | 1.37 |
| P Gemma receipt | 8 / 6 | 12659 | 5491 | 3082 | 3063 | 8041 | 1.36 |

Lowest applied margin 3,183.875 at A2 entry. Smallest availability cushion 25 percentage points. Pressure 1 throughout, swap 750.44 unchanged, maximum interval pageout growth 1.672. No samples below applicable floors or above pressure/paging limits. Time between observations remains unknown. A2 and W ran below their own cold floor for all 111 and 205 resident checks. Reapplying a full cold estimate to a resident owner would charge already-loaded work again.

First host observations after A1/A2 close were 12,400 at +0.161 s and 12,404 at +0.244 s. A3/W/L/P first post-close pools were 11,419/12,823/12,542/11,730 at +0.039/0.146/0.029/0.028 s. Final holder-clear checks reached 12,856/12,981/12,736/12,919 respectively. A lacks a matched release series. A's later oversized prompt interruption and L's fixture interruption remain recorded. A's missing same-store integrated reopen motivated B6.

## B2 · Adverse evidence

[Adverse replay](step7s8b/adverse-replay.jsonl) keeps measured failures separate from estimates. Historical pool-only points permit comparisons of bytes. The six G6/H traces provided 64 named observations including preflights. Each scenario uses a fresh baseline to isolate pressure, percentage and pool gates. Growth and exact trigger times between these observations cannot be reconstructed. No synthetic readings combine unrelated minima and maxima.

- Verified Gemma's historical 5,507,481,600-byte decline (5,252.344 MiB) in the local STEP7S4_FOREGROUND_RESPONSIVENESS_HANDOFF.md line 14 and STEP7S3C_REASONING_COMPLETION_MEMORY_ADMISSION_HANDOFF.md lines 9–12. The latter reports an interrupted Qwen run at 8,084,094,976 bytes (7,709.594 MiB). These are host-wide summary observations. The underlying external allocation traces were unavailable. Source fingerprints are saved with verification.
- The 7S4 foreground paired refusal at 7,971.375 was 220.625 below its historical 8,192 requirement and is 1,244.625 below today's Qwen floor. Separately `469b478d:docs/STEP7S4CD_HANDOFF.md` records an actual refusal at 8,354.469, short by 861.531. Qwen never constructed. Protected sequential entry instead saw 13,175.469, constructor end 7,388.234, generation minimum 7,113.703 and Gemma restoration entry 13,372.266. Older configurations supply risk evidence only.
- [G6](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) B stopped before worker input. C stopped at 717 private positions. Pressure peaked at 2, which fails the current worker check. Minimum pools were 5,122 and 4,570. Gemma-close snapshots had Qwen entry margins of only +50 and +523. Neither saved a finding. Both restored. The requested cancellation control stopped at normal pressure and supplemental C completed at normal pressure. All four reopened without pending work.
- [H](STEP7S6H_FINAL_ARCHITECTURE_HANDOFF.md) first journey stopped at 799 private positions. Qwen-close pressure 2 fails the worker check and the pool was 2,547 below Gemma entry. Whole-journey pageouts +10.906 MiB include restoration. No single paging cause can be inferred. The historical retry completed and consumed once with pressure 1 and +1.75 pageouts. Even that successful retry's immediate Qwen-close pool was 488.36 **below** fresh Gemma entry. Both restored and reopened with zero pending. The actual admission readings during recovery were unavailable.
- **Deterministic only.** Existing tests exercised construction cancellation, deadline, cooldown, invalid counters, worker pressure, deferred restoration, foreground reclaim, shutdown and exclusivity. Added [offline cases](step7s8b/test_calibration.py) verify inclusive floors, pressure and paging distinctions, unknown or busy holders, both close failures, post-close uncertainty and unmatched large artifacts. No intentional pressure, live failed release or weighted deferred restoration in B.

## B3 and B6 · One new protected journey

[Actual ledger](step7s8b/measurements.jsonl) · [Derived report](step7s8b/report.py) · [Observer changes](step7s8b/journey.patch). Single automatic G6 B seating task and ordinary follow-up. No separate reloads. Each model had exclusive ownership. These are three intervals within one process, with naturally different starting pools and shared file-cache history. They are not independent statistical trials.

### Measured admission and residency

All 181 checks accepted, including three outside the ownership intervals. Replaying their exact baselines and options agrees. Pressure 1, swap flat at 750.44, minimum availability 39%, whole-process observed pageouts +3.016 MiB. Peak guard-window pageouts by owner +0.156 / +0.047 / +2.813. No rejected, interrupted, failed or missing scheduled samples. All five generations ended with stop. MiB rounded to nearest unit below.

| Owner | Entry / margin | Post-weights / context pool | Cold / resident drop | Min reserve margin | Cold / resident checks | Max gap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 Gemma initial | 13119 / +5951 | 10568 / 9993 | 3129 / 3254 | 8329 | 11 / 11 | 0.89 |
| B2 Qwen | 13088 / +3872 | 7746 / 7116 | 6006 / 6032 | 5520 | 22 / 110 | 0.69 |
| B3 Gemma restored | 12878 / +5710 | 10351 / 9657 | 3228 / 3339 | 8002 | 9 / 15 | 1.17 |

Table uses guard samples as in A. Qwen resident guards ranged 7,056–7,557. A nearby generation-start observation reached **7,012.70**, a larger 6,075.75 decline and +5,476.70 reserve margin. Guard and observer extrema are both retained. B1/B3 resident guards ranged 9,865–10,326 and 9,538–9,951. Warm idle after the follow-up saw 9,955. No dedicated idle wait was inserted before relinquishing Qwen.

| Owner | Constructor / guarded acquisition s | Native close s | Peak RSS / footprint MiB | Immediately after close RSS / footprint MiB |
| --- | ---: | ---: | ---: | ---: |
| B1 | 2.726 / 3.313 | 0.101 | 4359 / 497 | 235 / 146 |
| B2 | 4.178 / 5.024 | 0.065 | 5003 / 415 | 235 / 232 |
| B3 | 2.233 / 3.052 | 0.092 | 4276 / 553 | 240 / 121 |

Peaks are component maxima across sampled events and the 100 ms process observer. RSS includes mappings. Footprint is a separate OS charge. Neither measures all GPU residency. The [A component breakdown](STEP7S8A_RUNTIME_BASELINE_HANDOFF.md) agrees with B's backend reports. Gemma attention K/V 119 MiB, rotations 4.06 and 5.31, reserved Metal/CPU compute 284.51/28.52. Qwen attention 34, recurrent state 50.25, rotation 2.12, compute 259.51/17.01. These distinct buffers, mapped file spans, host changes and process counters overlap in what they describe. No physical total inferred.

### Reclamation and background variation

Each cell below is actual seconds **after native close returned** and host pool MiB at sample completion. The named pre-close observations were 10,227 / 7,651 / 9,797. The first two rows have new construction in progress from the third scheduled observation onward. The last two Qwen-release probes ran late and the final one finished after the next constructor returned.

| Released | Immediate | Target 0.1 | Target 0.5 | Target 1.5 | Target 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | .024 / 13247 | .133 / 13247 | .530 / 13089 | 1.531 / 12710 | 2.027 / 12709 |
| B2 | .024 / 7665 | .133 / 7665 | .531 / 12881 | 2.300 / 9658 | 3.082 / 9936 |
| B3 | .031 / 11519 | .130 / 11519 | .548 / 12708 | 1.548 / 12720 | 2.049 / 12870 |

Gemma's first release preceded Qwen entry by 0.279 s. Qwen's RSS fell by about 4,094 MiB immediately while the host pool initially gained only 13 MiB. At +0.133 s the pool was still just 497 MiB above Gemma entry. At the **actual** fresh check +0.253 s it was 5,710 above. Full restoration took 3.176 s including the holder probe. No capacity retry was needed. Final Gemma close also showed delayed pool recovery. No evidence that reducing or extending the wait would improve safety. Holder clearance, host reclamation and completion of close are separate events.

Five no-owner samples before and five after, same offset schedule, spanned 2.019 and 2.014 s. Pool ranges 13,019–13,270 (251 spread) and 12,711–12,870 (159 spread). Post-run idle can include residual reclamation. File-backed pages represented 6,882 MiB before, 4,555 before Qwen close and 9,276 at final clearance. Compressor occupancy moved from 2,224 to 2,803 to 2,808 MiB at those points. File-cache replacement and compression are plausible contributors. Attribution to either model or other apps is unavailable. No drift subtraction.

The synchronous pre-close probes took 0.327 / 0.301 / 0.360 s, outside native close time. Guard reads, lsof, concurrent sampling and ledger writes add cost. Host snapshots near first draws completed 0.234–0.502 s after the draw signal. These are sequential counter queries. Brief construction peaks, exact reclamation timing, disk-cache warmth and per-allocation Metal high water remain unknown.

### Authority, delivery and cold reopening

The listener ran against a new synthetic profile. Background dispatch paused until the acknowledgment and authority checks were complete. The application chose the route. Request, source turn, generation, task, profile and session incarnation matched the exact current-user B input. The two durable acknowledgment rows carried the task ID. No forced tool call or injected finding.

- Route and acknowledgment used 857 and 686 input positions. Acknowledgment returned in 6.063 s. Qwen took 272 input positions and 62.892 s of generation, recorded 1,023 private positions, an application-budget boundary and 97 finding positions. The validated finding selected Pine at $93 with $7 left.
- Restored Gemma synthesized with 1,307 input positions. Public output gave Cedar $72 short on seats, Pine $93 qualifying and Oak $103 over budget. Delivery was observed 85.658 s after request start. The scheduler reported consumed. One archive, pin, continuation commit and consumption. Two validation calls do not imply duplicate findings.
- The subsequent ordinary tortoise-name request returned “Moss” in 3.162 s without delegation. After the warm idle checkpoint, shutdown and **immediate same-store cold reopening** matched the full saved state and five displayed messages including the continuation. Revision 2, one matching receipt and continuation, zero pending, zero approvals. No other fixture intervened. This supplies the missing check on the new journey. A's original store remains unverified.
- All 14 holder probes were clear for the queried file at their own checkpoints. Final queues empty, scheduler inactive, thread stopped, no live owner or lease, both GGUFs clear. Same-process reopening used a new store after closing the application. A process-crash test was outside this measurement. A correct answer here leaves J04 open.

## B4 and B5 · Calibration decision

**Retain the current policy.** The only supported candidate is the unchanged policy, replayed above and exercised on the matched tuple. It changes entry, reserve, failure behavior and restoration requirements by zero. Neither a new threshold nor a production defect is established. No search or production modification.

| Comparison, MiB | Gemma | Qwen |
| --- | ---: | ---: |
| Conservative allocation | 5632 | 7680 |
| Largest A/B constructor decline on guards | 3228 | 6006 |
| Largest A/B resident decline including extra observations | 3881 | 6076 |
| Allocation less largest A/B observed decline | +1751 | +1604 |
| Allocation less older reported decline | +380 | −30 |

These differences are estimates of distance to observed **host changes**. They are neither reclaimable bytes nor statistical safety margins. Gemma's older +380 is comparable in scale to short idle variation. Qwen's interrupted observation defeats any claim that 7,680 always bounds the host decline. It also cannot establish a new larger allowance from a single aggregated observation. Entry headroom, reserve and guard outcomes must be considered separately.

The B post-weight to post-context pool changes were −575, −630 and −694 MiB. Each exceeds the 512 MiB **remaining estimate** in magnitude. The smallest pool actually observed at the post-weight gate in B was 7,746 against 2,048 required. Post-weight margins were +8,520 / +5,698 / +8,303 and post-context reserve margins +8,457 / +5,580 / +8,121. A2 saw 7,598 there. The estimate is not a demonstrated upper bound near the gate. Some resident minima also occurred after construction. Neither the context delta nor a single low resident reading justifies moving the transient or removing a check. Keep the tighter cold and worker pressure gates, resident distinction and fresh restoration.

Before any later calibration, require comparable post-C backend reservations, faster boundary observations with measured overhead, matched no-owner drift and repeatable natural starts across cache states including lower legitimate margins. Record successes, refusals, stops and fresh restoration separately. Confirm artifact, context, cache, backend and hardware identity. Recheck negative cases and actual affected lifecycle before any production change. No manufactured boundary test or percentile guarantee.

## Concurrent feasibility · Counterfactual only

For every Gemma-resident guard subtract 9,216 MiB from the **then-live host pool** and check the incremental Qwen policy with a fresh baseline.

| Interval | Passing / observed | Min to max margin MiB | Below-floor adjacent endpoint span s |
| --- | ---: | ---: | ---: |
| A1 | 7 / 10 | −320 to +247 | 0.705 |
| A3 | 23 / 27 | −307 to +631 | 1.896 |
| L | 8 / 8 | +299 to +517 | 0 |
| P | 6 / 6 | +380 to +508 | 0 |
| B1 | 11 / 11 | +649 to +1110 | 0 |
| B3 | 15 / 15 | +322 to +735 | 0 |

These 77 correlated calls are not 77 attempts. Seven would miss the incremental floor. Spans sum gaps with two below-threshold endpoints, with no claim of continuous time below. A1 listening was about +497 before a −320 low. Positive snapshots omit later pressure, paging, holder checks and paired construction.

The demonstrated constraints are variable host headroom with a live model, real pressure stops, and delayed recovery. Persistent allocations and transient peaks both matter. The contribution of admission conservatism relative to physical demand is unresolved. Separate RSS peaks cannot prove fit. Shared Metal bandwidth, GPU scheduling contention, prefix survival, paired high water and responsiveness under simultaneous sampling remain unmeasured. Concurrent qualification belongs to **7S8F**. No change to H01, T05, J04, other [7S5 issues](STEP7S5_ISSUES.md) or suspended 7S7 work.

## Verification

[New results](step7s8b/verification.txt) and [reused A results](step7s8a/regression.txt) are distinct.

- Fresh first gate in the tracked export was 89 tests and 47 subtests across lazy duplex, independent runtime, native and 7S6F. Fresh diagnostic suite 24 passed, including the 20 boundary tests run first. [Artifact checks](step7s8b/test_evidence.py) compare offline replays, actual guard outcomes, configuration, ordering, persistence, consumption and cleanup. Repeated executions are counted once.
- Fresh collection confirmed 332 vocabulary-linked tracked and 1,070 maintained tests. All 17 frontend tests passed again. Before the observer patch, compared app, tests and scripts in both exports with A excluding caches. No differences. Rechecked historical outputs against their references and A digests.
- **Reused** A full passes of 332 + 215 subtests and 1,070 + 464 subtests, nine G.3 recovery cases, 46/38/50 ordered B/D/F rows (134), twenty durable byte-reference rows, native, vocabulary, routing and fixed prompt references. No new full runs, regenerated expectations or expanded quality claims. Coverage includes delegation defaults and disable, user/profile/session authority, cancellation, ownership, approved memory, persistence and exactly-once delivery.

## 7S8C design only · KV-cache and compute-buffer optimization

Start with the exact effective tuple above, protected sequential and current policy. **No C experiment executed.** Do not change reasoning, sampling or production defaults. An unmatched tuple needs independent headroom review even if fallback numbers coincide. Verify locally supported Metal kernels, binding constants, actual cache layout, alignment, flash support and any silent fallback first. Reject unsupported combinations and preserve failures.

1. Bound the first pass to at most six guarded constructions per role. Reuse each residency for a fixed short prompt, warm shared-prefix repeat, changed suffix and one workload near the original context budget. Compare against the same frozen inputs, seed and existing A/B evidence. Stop at denial, resource cancellation, unexpected fallback or material regression. No automatic retry.
2. Use three slots at Q8_0 and original contexts for 512/256, 512/128 and 256/128. Compare reported compute buffers, graph splits and nodes, constructor and resident minima, prefill time, first draw, decode, pageouts and post-close recovery. Prioritize this comparison. The current Metal reservations of 285 and 260 MiB are larger targets than shrinking 34 MiB of Qwen attention. Smaller microbatches could cost throughput. Measure the difference.
3. At one fixed batch pair use up to three more slots for an F16 K/V reference, one supported lower-memory pair and one supported mixed pair preserving K precision. If using a lower format such as Q4_0, confirm both K and V kernels on the installed backend before selecting it. Where flash or rotation constraints prevent a pair, record unavailable. Compare actual backend bytes. Even halving today's attention saves only about 60 MiB Gemma or 17 MiB Qwen before overhead. Treat Qwen's recurrent 50.25 MiB separately.
4. Only after a safe screen, allow a separate expansion gate of one Gemma 8192 and one Qwen 4096 trial against matched 4096/2048 controls. Defer Qwen 8192 unless 4096 passes with ample independent construction and restoration evidence. Re-evaluate graph workspace and recurrent slots. A's Q8_0 full-cell attention projections are 238 MiB Gemma at 8192 and 68/136 MiB Qwen at 4096/8192. These exclude graph changes and require validation. Enlarging context consumes capacity.
5. Measure exact prefix reuse versus evaluated positions, normalized log-probability or top-token drift on identical teacher-forced suffixes where exposed, route and acknowledgment integrity, conversational fidelity, numerical signs and totals on B/D/F, archived evidence, continuation and same-store reopening. Keep private reasoning private. Require one protected end-to-end comparison for any finalist before recommending changes. If quality or recovery differs, keep the baseline pending investigation. Revisit admission only with measured whole-lifecycle differences.

## Verdicts

| Area | Verdict | Basis |
| --- | --- | --- |
| Historical replay | PASS | Six intervals and all saved readings accounted for with explicit baseline limits |
| Adverse evidence | PASS WITH LIMITATIONS | Real refusals and stops plus deterministic paths, incomplete original counters |
| Measurement quality | PASS WITH LIMITATIONS | Actual clocks, matched idle and boundary probes, sparse host sampling |
| Gemma admission calibration | PASS WITH LIMITATIONS | Retain 5,632, historical allowance distance small |
| Qwen admission calibration | PASS WITH LIMITATIONS | Retain 7,680, interrupted observation exceeded estimate |
| Constructor safety | PASS WITH LIMITATIONS | Three successful guarded constructions, near-floor transients unresolved |
| Resident execution safety | PASS WITH LIMITATIONS | Healthy guarded generations and historical stops, no sustained proof |
| Reclamation | PASS WITH LIMITATIONS | Release and delayed recovery observed, next construction overlaps later probes |
| Restoration | PASS WITH LIMITATIONS | Fresh actual admission passed, deferred path deterministic only |
| Protected sequential execution | PASS | One scoped journey through same-store cold reopen and cleanup |
| Concurrent feasibility | ISSUES | Prior paired refusals, variable margins, no paired qualification |
| Engineering regression | PASS | Fresh focused checks plus verified unchanged A coverage |
| **Overall 7S8B** | **PASS WITH LIMITATIONS** | Defensible retention, production reliability still unresolved |

Stop after handoff. Next phase is 7S8C only on separate authorization.
