# Akane 7S8F · Production runtime handoff

**Ship the verified per-model changes with protected local execution. Keep paired operation disabled.** On the 18 GiB M3 Pro, both models loaded once under strict admission. During the first foreground interruption macOS reached pressure level 2. Qwen cancelled before drawing a token. Gemma answered, but there is no live proof of a conversation interrupting and resuming private reasoning. The safety stop is final for F.

The text Celestial AI Companion keeps its weights, contexts, sampling, message authority, reasoning allowance and durable conversation protocol. No dependency, guide, UI, network service or speech change. F ends here.

## What shipped

| Local commit | Production change | Operational effect |
| --- | --- | --- |
| `387e210` | Resolve the verified local Gemma profile and set the named lazy parameter before construction | AUTO → ON for the eligible per-layer embedding table at startup and restoration. Qwen stays AUTO. |
| `33e9c24` | Limit Gemma text output to the last logits row | Native default 0 → 1 maximum output row. |
| `8703de5` | Independently qualify the Qwen text path | Native default 0 → 1. Includes the private boundary, final JSON and shared text evaluation path for maintenance. |
| `e1bcdff` | Select protected execution before construction and defer cold maintenance during demand | Replace a static overlap decision with per-lease admission. Unqualified or explicitly sequential deployments park and restore. Status records eligibility, decision and reason. |
| `e2cb631` | Add foreground priority with a condition and native fences | Local paired mechanism implemented and tested. Its production qualification set is empty. No opt-in bypass. |
| `1d08abc` | Separate Gemma's guarded profile from the worker location | An existing external worker requires no local Qwen artifact or local device arbitration. |
| `3681328` | Preserve the refused pair, offline replay, regression evidence and operator settings | The verifier requires the observed failure and closed gate. |

The default request for concurrency remains true. With the current empty set the actual local policy is **sequential**. A parked foreground request asks for reclaim and stays a draft. The app releases and verifies Qwen before restoring Gemma under fresh checks. Deferred restoration can be tried again on a later eligible request. It never silently submits the draft. Cold discretionary maintenance stays queued through demand and a one-second quiet interval. User work takes priority. No change to L3 eligibility, publication or history retention.

On a future verified pair only, a healthy, cold, pre-construction pool shortfall permits one protected handoff on the same job. A healthy resident worker can be reused against its original baseline. Pressure, paging, bad counters, holder uncertainty, cancellation, release failure or any started load cannot trigger a second attempt. The existing application, schedulers and owner threads keep their responsibilities.

## Measured memory

All values below are MiB. [Per-case replay](step7s8f/replay.json) includes entry, weights, context, high water, pool and settled values. Measurements are single observations on a shared host with different cache states. No deltas are credited to admission.

| Comparison | Before | After | What the difference means |
| --- | ---: | ---: | --- |
| Gemma eligible file pages present after matched work, G1A → G1 | 1,512.02 | 9.23 | **1,502.78 fewer MiB** of the table present, measured from unrounded values. Restored G1 had 9.25. |
| Whole Gemma file present, same point | 4,005.33 | 2,517.63 | Includes the table. Reclaimable file state varies with prior use. |
| Process RSS peak, same cases | 4,483.84 | 3,029.11 | Resident mappings contribute. |
| Darwin physical footprint peak, same cases | 503.35 | 506.29 | No measured reduction in this accounting charge. |
| Gemma Metal / CPU compute reserves, G1 → G2 | 284.51 / 28.52 | 102.09 / 24.53 | **182.42 MiB** less Metal reservation. G2 started with the table already cached. |
| Qwen Metal / CPU compute reserves, B → Q1 and P1 | 259.51 / 17.01 | 57.42 / 17.01 | **202.09 MiB** less Metal reservation. |

[Gemma loading](step7s8f/gemma-lazy.json), [Gemma rows](step7s8f/gemma-row.json), [Qwen rows](step7s8f/qwen-row.json) and [protected production run](step7s8f/protected.json) give the denominators. G1 and G1A started with 0 and 9.25 MiB of the table present. G2 reached 3,029.33 RSS and 503.66 footprint. The row changes earned adoption on smaller repeated reserves with matched behavior. Reservations, mapped ranges, RSS, footprint, available pool and compressor are overlapping or different measures.

P1 RSS / footprint moved from 159 / 100 at admission to 2,756 / 203 at G weights and 2,890 / 337 at G context. After parking G, Q measured 5,157 / 177 at weights and 5,203 / 267 at context. New G after Q closed measured 2,871 / 401 at context. Context lifetime includes G KV 34 + 85 and rotations 4.06 + 5.31, Q KV 34, rotation 2.12 and recurrent 50.25. CPU output buffers were 1.00 and 0.95. Closing each owner releases its context and native resources. File pages may persist. Scratch inside arenas, staging and driver high water cannot be separated reliably. [Allocation map](step7s8f0/MEMORY_ACCOUNTING.md) and [raw construction records](step7s8f/P1.jsonl) cover those limits.

| Case | Peak RSS / footprint | VM pool entry → minimum → settled | Max wired / compressor occupied / represented increase | Min available | Pageout growth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 forced protected, includes teacher control | 5,640 / 551 | 13,169 → 6,987 → 12,127 | 5,289 / 873 / 1,824 | 39% | 3.813 |
| P1 shipping selection | 5,288 / 551 | 12,733 → 7,397 → 12,419 | 5,040 / 397 / 632 | 41% | 0.875 |
| X1 candidate, stopped | 8,069 / 668 | 12,956 → 3,833 → 11,936 | 7,991 / 1,096 / 2,638 | 21% | 0.188 |

Swap did not grow. The three increase columns are independent host maxima above admission, with sparse full VM samples, longest gaps 62.58 / 58.93 / 7.79 s respectively. Active guards separately read pressure, pool and paging on the existing cadence. Process polling targeted 100 ms. Short peaks and attribution to a specific owner remain uncertain. Settled RSS / footprint was 266 / 116 in P1 and 289 / 189 in X1.

**Keep 512 / 256 for both roles.** Earlier smaller logical batches did not reduce graph sizes at equal microbatch. Both new one-row reserves are below the prior 512 / 128 stock-row results. No measured evidence ties the pressure event to enough remaining scratch to justify sacrificing first-piece latency or Qwen's completion margin. No reduced-batch sweep or repeat after the stop.

## Service and fidelity

| Instrumented Gemma case | Startup / restore constructor | Acquisition to first public piece | Warm first draw / public piece / full reply |
| --- | ---: | ---: | ---: |
| G1A stock | 2.397 / 1.494 s | 5.466 s | 0.559 / 0.923 / 1.182 s |
| G1 lazy only | 1.883 / 1.181 s | 4.883 s | 0.458 / 0.814 / 1.067 s |
| G2 lazy and last | 0.741 / 0.756 s | 3.101 s | 0.352 / 0.532 / 0.652 s |

The first request evaluated 821 positions. Warm reuse saved 796 with 23 evaluated, the suffix edit evaluated 24. Five rendered inputs, answers, evaluated counts and six teacher positions matched controls. The long prompt evaluated 1,860 positions. These observations include instrumentation, natural file warming and only one run per condition. They establish neither a latency distribution nor a streaming guarantee.

P1 used the true concurrent request with an unqualified profile. The HTTP acknowledgment began at 4.139 s. Q constructed in 1.611 s, had a first draw at 0.953 s and generated for 58.736 s at about 19.4 decode tokens/s. **Gemma was parked for approximately 63.48 s** from release start to restoration return. This is the service limitation users will notice. Delivery came 68.77 s after persisted acknowledgment. The next ordinary reply began at 1.613 s and finished at 1.718 s. Q1 took 58.020 s for worker generation and 67.28 s across the park including the extra control. No live retained-worker timing is qualified.

Both journeys used the exact current user message and source, acknowledgment before dispatch, 1,023 private tokens plus one boundary, 97 final tokens and one validated finding. All 1,122 Q submissions per journey marked one output row. The worker prompt and finding matched B and the earlier EM result. Publication, one consumption, follow-up and five-message cold reopen passed. Private text stayed out of the ledger.

**Quality remains mixed.** The worker chose Pine but omitted Cedar's total. Q1 reproduced EM's wrong sign and missing totals in public. P1 gave Cedar $72 with insufficient seats, Pine $93 with $7 left and Oak $103 over budget. The rendered synthesis inputs differed in three occurrences of the task UUID. [S1 stock Gemma](step7s8f/S1.jsonl) reproduced each exact public answer with the corresponding input, including the error. This bounded control found no evidence that the memory choices caused the error. Preserve it for future conversation evaluation.

## Why pair qualification stopped

[X1](step7s8f/X1.jsonl) was a single isolated qualification attempt. Strict extra prescreens with G live gave 10,139.63 and 10,063.77 MiB. Actual Q entry had 10,073.22 MiB against 9,216 required. The owner intervals overlapped for 2.238 s from Q ready to Q release start. G demand arrived during Q construction. The first Q fence completed 3.433 s after demand at position zero. G produced a first public piece at 4.660 s and committed at 5.483 s.

During G's turn the strict worker guard saw pressure 2 at 21.119 s, with 21% and about 3,855 MiB available in the pool. G alone could finish under resident foreground policy. Q unwound 0.200 s after the logged denial and closed after 0.373 s. Both models were closed after 0.598 s. No retry. No worker draw, resumed generation or finding. The unrelated warm G solo control was 1.220 s to first piece. The matched warm interruption and its 3.220 s screen were never reached. The cold turn had a different prompt. There is no live warm reuse, completed paired delivery, voluntary paired cancellation or idle eviction proof.

The local gate uses one permission, retains model affinity, fences the owning context and checks demand before the next private or public step and the pending boundary evaluation. Dispatch pause remains separate. Tests cover commit before same-worker resume, cancellation while waiting, deadline, failure to synchronize, owner cleanup and idle eviction. No claim of simultaneous device execution.

## Release gates

| Candidate | Infrastructure | Resource safety | Configuration effects | Intelligence |
| --- | --- | --- | --- | --- |
| G lazy | Startup and restore passed | Passed, plus stronger G margins | Matched five turns and teacher control | Bounded tasks passed |
| G last | 59 observed submissions, restore passed | Passed | Matched G1, smaller graph | Same answers, synthesis risk below |
| Q last | Private boundary, JSON, authority and delivery passed | Passed solo | Same finding and Q0 teacher control | Correct choice, incomplete worker total |
| Protected selection and maintenance | Real P1 handoff and reopen passed, scheduling races covered in fixtures | Passed P1, refusal and recovery fixtures passed | Expected park and delayed service | P1 public correct, Q1 public wrong, both reproducible on stock |
| Local pair | Only cold handoff and drain observed | **Failed operating gate**. Guard enforced | Effective profiles confirmed, resumed behavior unknown | No worker answer |
| Separate-host boundary | Local role resolution and existing remote fixtures passed | Local guard retained, no physical external host trial | Independent overrides, no local Q load | Remote quality untested |

## Settings and rollback

Restart the backend after changing a setting. The popup may reuse an existing process. Set just the variable for the feature to roll back. This example restores all stock native choices and forces sequential operation.

```sh
AKANE_NEXT_L1_EMBEDDING=auto AKANE_NEXT_L1_OUTPUTS=stock \
AKANE_NEXT_L2_OUTPUTS=stock AKANE_NEXT_L2_CONCURRENT=false \
.venv/bin/python -m app popup
```

To return to the new requests, remove those overrides or set `on`, `last`, `last` and `true` respectively. Status exposes requested and effective settings, profile reason, execution policy, eligibility and last lease reason. Unsupported build or artifact capabilities retain stock behavior. The resolver checks installed 0.3.38, selected library and binding hashes, context, file name, size and tensor-directory digest, then checks file identity at load. It does not hash both payloads on each launch. Incompatible all-logits, embedding, draft or multi-sequence requests cannot use the limited text path. No automatic retry of a failed constructor.

Gemma 4 E4B 4,096 and Qwen3.5-9B 2,048 retain the existing GGUFs, full Metal, Q8_0 K/V, mmap, flash attention, six threads and sampling. Private 1,024 including boundary, final 256, private 72 s, execution 120 s, queue 24 s, load 20 s. Cold floors remain 5,632 / 7,680 plus 1,536 MiB, post-weight 512 plus 1,536 and running reserve 1,536. Minimum 10%, pressure 1, no swap growth and ≤8 MiB pageout growth for loads and worker. Only already resident foreground can tolerate pressure 2 with reclaim and 32 / 32 MiB limits. Prior EC pressure failure, GI cancellation and deferred restore remain adverse evidence.

## Verification, workspace and next decision

[Commands and limitations](step7s8f/VERIFICATION.md) · [progress](STEP7S8F_PROGRESS.md) · [restart](STEP7S8F_RESTART.md) · [offline verifier](step7s8f/verify.py)

- Model-free tracked defaults and forced sequential each passed 355 tests and 215 subtests with eight vocabulary skips. Maintained overlay initially passed 1,092 and 464 subtests with those eight skips and one missing digest file. The separate CPU-only pass closed all nine gaps. No unresolved test failures. Frontend 17 passed. B/C/E offline 24 / 13 / 10 passed after the documented B fixture and reference correction.
- Seven inference cases, six completed and one pressure stop. 616 accepted decisions, one refusal, 75 clear holder checks plus two resident checks. V1 added four clear checks. Owners, queues, worker threads, temporary links, patch and process/listener checks reconciled. No service left running by F.
- Local main began at `616e9a8`. Final app tree `055753b38342be4c824b4895854f0cf6590bf9cb`. The last handoff commit is documentation only. No push. The two original staged UI paths, eight working paths, 6,329 untracked entries and 34 collapsed ignored entries remain. Original SHA-1 fingerprints for staged diff, working diff, untracked names and collapsed ignored names are `8e4cc9d7d06cbed40db1977a21eab592d01f0038`, `cc4e9a1ff5bcf863bf7ac5b46acb8d3afd43d8c6`, `5d71648301ce36efe4e25356736c361800581d5c`, `ec1a31b4ae5632b7ad25645f1193fb110df09721`. 202 pre-existing asset checks passed. Six owned app files match Git, the other 48 match intake. Model lengths and 44 installed versions unchanged.

**Recommendation.** After review, proceed to [7S8G memory intelligence and continuity](step7s8f0/REVISED_ROADMAP.md). Check retrieval and correction across store sizes, deferred maintenance catch-up and attribution without starting another runtime audit. Keep the Pine failure and the long foreground gap visible. A focused concurrency follow-up is necessary before promising uninterrupted local service. Require a credible reduction in physical pressure or separate hardware before another live pair. Retain the same-thread resume and once-only delivery gates. The existing external-worker boundary keeps local Gemma optimizations independent. Hosting Qwen separately could remove its weight and context burden from the Mac. Other hardware's throughput, deadlines and service remain unverified. No new server, deployment or 7S8G work was started.
