# Step 7S8H · Sustained runtime production handoff

**PASS WITH LIMITATIONS** on the 18 GiB Apple M3 Pro. Local commits on main. Concurrency remains experimental and OFF by default. The production pair registry is empty.

The Settings-only restart worked. During one successful Qwen execution Gemma completed three replies during private reasoning and a fourth during the final finding. A warm second task finished with 507 finding tokens. Both results were delivered once. A separate factory task hit its 120 s deadline. The new limit gives long answers more time, with no guarantee that every task fits. The successful run covers five minutes on one machine.

[Verification procedure](step7s8h/VERIFICATION.md) · [Native results](step7s8h/results.json) · [Progress](step7s8h/PROGRESS.md) · [Restart record](STEP7S8H_RESTART.md)

## Desktop activation and Settings

Launch with `python3 -m app popup`. Save **Concurrent GPU Inference**, then quit and reopen the companion and its backend. A separately managed live backend keeps its original interpreter and settings until it restarts. The popup attaches to an existing healthy service or starts the local server on a bound loopback socket. Profile ownership still requires the server lease.

The temporary launcher correctly identified an interpreter risk. Both installations reported llama-cpp-python 0.3.38. Global Python had three different native library hashes and reproduced the unsupported binding condition. The checkout environment matched all three. The original process is unavailable, so attribution to that interpreter remains probable. A stale backend can also preserve an earlier failure. An override can change the request but cannot make mismatched binaries valid. Commit 216f29b selects the checkout interpreter before configuration, checks for an incomplete environment and bounds re-execution to one attempt. Binding, source, layout and file identity checks remain in force.

Settings saves the boolean `NEXT_L2_CONCURRENT`. The prefixed environment variable `AKANE_NEXT_L2_CONCURRENT` takes precedence, followed by the bare environment key, local configuration, saved value and OFF. Unknown preference keys remain invalid. In S1 the backend stayed OFF after saving ON and reported restart required. C1 and E1 reopened ON without either environment variable. The real desktop entry and bridge were exercised with an instrumented window loop in a synthetic project. Tests also cover OFF after restart and override locking.

Commit e683c9c puts model status and three daily toggles on General. Advanced covers mode, context, lazy and asynchronous work, idle seconds and diagnostics. Paths and the remote endpoint are under developer configuration. Appearance and confirmed data reset remain available. Health and terminal history refresh every two seconds while General is open without replacing drafts. The UI distinguishes requested, blocked, loading, resident, active sampling, fallback, recovery and failure. Simultaneous generation requires overlapping open sampling intervals. The last failure includes an action. Keyboard focus and hover expose full failure text. Copy uses selected telemetry fields and omits IDs, free-form errors, paths, prompts and credentials.

At 860×560 the General panel measured 360×356 with no scrolling. Expanded Advanced reached 360×451 with internal vertical scrolling and zero horizontal overflow. Headless Chromium passed keyboard open, toggle, save, restart notice, draft preservation, polling, idle changes, copy, reset, Escape, override locking and tooltip bounds. Large character art and web fonts were omitted. Native WebView rendering remains unverified.

## Completion and privacy

The inspected checkout still had 256 finding tokens. Commit ea4920e replaces that fixed allowance for qualified deliberate automatic work. The renderer tries 512, 384, then 256 against the actual prompt. It preserves the original full private allowance where possible, reverting to the prior fit for long mandatory evidence. Within 2,048 positions, private work gets up to 1,024 including its boundary and at most 72 s. The final allowance includes the verified stop. Neither a cut-off JSON object nor a complete-looking result lacking its verified termination is accepted. Required task text stays intact. Existing source validation, context limits, character cap, structured grammar and authorization still apply.

[Four Qwen vocabulary examples](step7s8h/budgets.json) required 58, 168, 277 and 431 positions with stop. The caps fit 2, 3 and 4 examples respectively. The current concise, conclusion-first guidance was retained. Shorter answers alone would not cover the measured longer outputs. The previous 1,023 private, 253 finding, 1,276 sampled failure was simulated with a length stop and rejected as finding exhaustion. The same counts with other stops produce different diagnoses. The historical cause remains unknown.

Commit afd546e allows 144 s by default for the qualified local deliberate profile with concurrency requested. OFF stays at 120 s. Explicit shorter overrides remain effective. Pair eligibility requires 120–144 s. C1 used 56.83 s for 475 finding tokens. At that rate 512 take about 61.3 s, leaving roughly 10.7 s beyond the 72 s private ceiling. E1 did not need the entire extension. The factory task was never retried.

Commits 7cedd65 and 2724d3d capture detached L2 terminal metadata before native teardown. A private atomic profile file, `l2-diagnostics.json`, retains 32 sanitized rows across restarts and managed relocation. It contains task and epoch IDs, status, fixed reason and advice, stop, phase times and counts, policy, lease, residency and available guard readings. Missing measurements remain unknown. The authenticated task view retains its legacy failure and adds terminal data. Settings exposes bounded history. Invalid history is preserved with memory-only recording when safe to open the profile. Unsafe storage permissions still fail discovery.

The taxonomy distinguishes admission, construction, pressure, paging, invalid counters, queue expiry, execution deadline, private termination, finding exhaustion, missing end turn, malformed finding, context fit, native exception, cancellation, shutdown, stale authority and delivery failure. Terminal state cannot authorize a continuation. A delivery fault leaves the saved result subject to existing retry and source checks. No raw prompts, partial answers, private reasoning or exception text enter diagnostic history.

## Native measurements

[Protected S1](step7s8h/S1.jsonl), [concurrent C1](step7s8h/C1.jsonl) and [endurance E1](step7s8h/E1.jsonl) used the verified 4,096 Gemma and 2,048 Qwen contexts, full Metal layers on MTL0, separate owners and Q8 KV. S1/C1 used ea4920e. E1 used afd546e. All three used the older admission floors. The final retrieval, admission, UI and flat-store changes have deterministic regression coverage.

| Work | Lease | Load s | Private tokens / draws per s | Finding tokens | Execution s | Outcome |
|---|---|---:|---:|---:|---:|---|
| S1 warehouse | Protected cold | 3.35 | 1,023 / 20.78 | 342 | 82.95 | Consumed once |
| C1 factory | Simultaneous cold | 3.22 | 1,023 / 16.49 | 475 | 120.05 | Deadline, no finding |
| E1 theater | Simultaneous cold | 5.23 | 1,023 / 15.59 | 118 | 82.32 | Consumed once |
| E1 warehouse | Simultaneous warm | 0 | 1,023 / 19.02 | 507 | 113.99 | Consumed once |
| E1 cancellation | Simultaneous reload | 3.09 | 43 before cancellation | 0 | 4.34 | Cancelled, foreground completed |

Rates use the first and last private draw timestamps. The warm job reused Qwen with no competing chat. Both warehouse answers incorrectly picked three trucks and three vans for $191. Four trucks and one van carry 55 boxes for $184. Theater selected shop B correctly at $124. Infrastructure success and answer accuracy are separate.

| E1 chat phase | Gemma draws | Qwen draws inside Gemma span | Qwen span s | First visible s | Reply s |
|---|---:|---:|---:|---:|---:|
| Trail, private | 63 | 63 | 5.684 | 1.761 | 7.293 |
| Garden, private | 108 | 106 | 10.174 | 1.765 | 11.906 |
| Cello, private | 46 | 45 | 4.063 | 1.629 | 5.595 |
| Bread, final | 30 | 8 | 1.343 | 1.628 | 3.260 |

Qwen retained one private sampler and execution, with distinct Gemma and Qwen contexts, workers, schedulers and cancellation tokens. No reset or owner release intervened. These are overlapping sampling spans on two Metal-backed models. Individual GPU kernel scheduling was not measured. C1 also recorded 60, 17, 50 private and 8 final draws inside four replies, first visible 1.454–1.941 s, total 2.765–7.327 s. Delegation acknowledgments were slower at 4.13–6.52 s. First-visible timing starts at the synthetic send and ends at the public delta callback. Cold load, protected handoff, UI paint and long histories can give different latency.

## Memory policy and resource lifecycle

All values below are MiB. Guarded pool means the host VM pool. RSS includes mappings. Darwin physical footprint is a separate process charge. The sampled maxima can miss shorter peaks. These metrics do not isolate Metal pages or attribute all host changes to Akane.

| Run | Pool start / minimum / after close | Max RSS / footprint | Guard checks | Pageout increase |
|---|---:|---:|---:|---:|
| S1, 108.40 s | 13,494 / 6,754 / 12,620 | 5,667 / 538 | 235 | 1.516 |
| C1, 135.73 s | 12,783 / 4,095 / 12,328 | 8,054 / 708 | 260 | 2.656 |
| E1, 303.67 s | 12,589 / 3,502 / 12,141 | 8,474 / 708 | 556 | 1.359 |

Pressure stayed at 1, swap at zero and no policy check denied work. The [reduction](step7s8h/results.json) records construction windows, guard samples after weights and context, prefill, decode, final generation and chat. In E1 Gemma saw 12,544 before construction, 9,973 after weights and 9,742 after context. Cold Qwen saw 9,603, 4,509 and 4,178 respectively, reaching 4,176 during construction. Qwen prefill reached 4,062, private overlap 3,798 and theater finding 4,078. The warm finding reached 3,502. Pool recovered from 4,229 while idle to 9,457 after unload. Reload saw 9,470 before construction and 4,478 after context. Do not sum RSS, footprints, mapped model sizes or the host pool decline.

Commit b7710b2 changes only measured cold estimates for the standard verified local profile on this host. The temporary Qwen estimate of 5,632 was withdrawn before testing. The E1 incremental decline through warm use was 6,101, C1 was 5,704 and earlier H-A H1 was 6,059. Gemma needed about 3,000 in E1. The estimates leave additional margin.

| Cold policy | Historical | Verified optimized |
|---|---:|---:|
| Gemma allocation / entry with reserve | 5,632 / 7,168 | 4,608 / 6,144 |
| Qwen allocation / entry with reserve | 7,680 / 9,216 | 6,656 / 8,192 |
| Combined allocations plus one reserve | 14,848 | 12,800 |

The combined figure is planning arithmetic. Actual checks are incremental. Warm reuse still requires live checks and the 1,536 running reserve. The 512 post-weight allowance remains inside the cold budget. There is no claim of 2 GiB physical savings. The newly accessible band was boundary-tested with fixtures only. Unsupported hosts, bindings, identities, paths, layouts, contexts or profiles retain conservative sizing or fail closed. Custom policies remain intact. A clean initial capacity shortfall may select protected handoff. Pressure, invalid counters, paging and failures after construction begins cannot use this exception. Existing available-percent floors, pressure, paging, cancellation and restoration gates remain.

**Further allocation choices.** Retained F lazy embeddings, last-row logits and 512/256 batches. [F compute reservations](STEP7S8F_PRODUCTION_RUNTIME_HANDOFF.md) are 102.09/24.53 Gemma and 57.42/17.01 Qwen Metal/CPU. The pinned binding allocates a virtual NumPy scores array. Its nominal capacity does not establish resident cost. Token preparation is bounded by context, and optional rerendering happens before sampling. A smaller logical batch alone lacked evidence of benefit. Prior smaller microbatches changed reservations without proving equivalent physical savings on the optimized paths. No 512/128, 256/128, 256/64, 128/64, 128/32 or 64/32 trial was justified here. No new buffer saving is credited. Repeated initialization is avoided during warm reuse. No dependency, weights, context, offload or quantization changes.

**Lifecycle.** Commit 3edcf20 exposes 1–86,400 whole idle seconds with default 60. Simulated 60/120/300 s timers start after release and stay disarmed during inference. E1 completed warm execution at about 226.8 s, closed Qwen at 287.0 s and reloaded at 293.9 s. Cancellation during another Gemma reply left the reply available. Shutdown drained the schedulers, closed both contexts and left one observer thread. Reopening found no pending deliveries. Post-exit holder checks were clear.

Reasoning keeps priority over background maintenance. The existing one-second cold maintenance deferral, cancellation and quiet catch-up remain. Foreground requests preempt maintenance. No uninterrupted maintenance overlap was qualified. Sharing a warm worker outside user work avoids another owner. The existing G interrupted-backlog test verifies resumption after reopen. Scheduler defaults bound pending work at four background and eight foreground entries with 32 retained jobs. An extra 36 alternating malformed/native failures, four idle releases and a final success verified bounded retention and recovery in the synthetic scheduler. Separate tests cover pressure refusal, protected fallback, constructor failure, revoked sources, queued shutdown, cancellation and duplicate delivery.

## Retrieval and contention

Commit 89679c6 reuses immutable sibling history entries after private descriptor checks, a fresh full read and a matching digest. Fresh JSON objects protect against caller mutation. At most 32 sibling documents with 128–4,096 entries and at most 2 MiB each qualify. The approval snapshot stays capped at 50,000 records and 64 MiB. Its lexical index starts at 512 records with fallbacks at 600,000 postings or about 100,000 terms. Current eligibility, exclusions, correction ancestors, pins, dates, source ownership and derived evidence remain checked. Byte changes invalidate reuse. Close releases the caches. The design avoids a second authoritative database and keeps live validation under the profile lock. Unlocking mid-selection would require another consistent read of every authority input.

Matched synthetic profiles with the local semantic encoder. Times in milliseconds, before → after.

| Records | Cold | Warm median | Warm p95 | Median lock hold | Contending reader |
|---:|---:|---:|---:|---:|---:|
| 100 | 206 → 113 | 13.9 → 12.8 | 63.2 → 56.6 | 13.6 → 12.6 | 12.5 → 12.8 |
| 1,000 | 164 → 165 | 38.0 → 23.7 | 85.5 → 68.6 | 37.2 → 23.2 | 39.0 → 25.8 |
| 50,000 | 3,351 → 3,330 | 1,780 → 775 | 1,965 → 1,063 | 1,734 → 754 | 1,723 → 1,010 |

At 50k, median archive work fell from 908 to 183 ms and ranking from 345 to 130 ms. Fresh approval/source work stayed near 319 ms and history fell from 82 to 77 ms. The lock still covers most selection time. High-water RSS rose from 463.42 to 483.91 MiB. The [before](step7s8h/before-50000.json) and [after](step7s8h/after-50000.json) query results matched exactly at all sizes, with 12 correct of 13 returned and 13 expected, zero negative injections. Recall still misses one positive. Tests cover same-size edits with restored timestamps, changed permissions, scope, supersession, exclusions and withdrawals. These timings are one matched series. They do not promise subsecond cold or tail latency.

## Verification and release boundary

| Check | Result |
|---|---|
| Tracked pytest | 404 passed, 215 subtests, eight vocabulary skips |
| Maintained pytest | 1,141 passed, 464 subtests, eight vocabulary skips, one missing file in the model-free export |
| Guarded supplemental pass | All eight skipped cases and the missing model digest case passed with real files, nine total |
| No-model verification | 147 tracked and 792 maintained unittest cases plus CLI smoke checks passed. Maintained used synthetic digest input |
| Frontend | 20 Node tests in each export and the popup fixture passed |

See [execution details and caveats](step7s8h/VERIFICATION.md), [regression summaries](step7s8h/regression.txt) and [V1](step7s8h/V1.jsonl). The suites overlap. Configuration, launcher, binding/profile, authorization, worker scheduling, budgets, structured validation, delivery, cancellation, memory, maintenance, relocation, storage and HTTP were exercised. The native series did not force pressure or invalid construction. Failure injection and lower-floor qualification were synthetic. The ambient settings-dependent 121 s check and missing digest input are documented separately.

**Limits.** One machine, short runs, no all-day soak, no hardware trial near the lower boundary, no proof of overlapping GPU kernels and no guarantee against host contention. Warm recall costs additional bounded memory. The pressure and paging monitors must stay enabled. No real user data or preference was intentionally changed. No remote push or outside service shutdown.

**Recovery.** Save concurrency OFF and restart the owning backend to restore protected operation. Remove conflicting launch overrides first. Set idle unload to 60 for the default lifecycle. If admission needs rollback, revert only b7710b2 on the product branch and reverify, retaining diagnostics and the managed-store compatibility fix. Retrieval can be reverted separately at 89679c6. Do not downgrade a managed profile containing the new diagnostics file to a reader that rejects it. Preserve all user files and use a compatible reader.

**Identity.** Final production commit `2724d3dd8a56c15d0ac9f836bca8eeffba2a74ca`. Final verification commit `ab0094916ce9be7509aaaa22ae778ee91e97669c`. Final application tree `0194d397d0e0652b063a1576c711de7f05157a3f`. The closing commit adds this handoff and checkpoint updates only. Resolve its exact ID with `git log -1 --format=%H -- docs/STEP7S8H_SUSTAINED_RUNTIME_HANDOFF.md` at delivery. The closing ID is also reported in the completion message.

**Roadmap.** V1.0 remains a text-based Celestial AI Companion. The next recommended milestone is a bounded daily-use release trial with new tasks, opt-in concurrency, first-visible latency, guard and delivery tracking, and longer correction and maintenance histories. Keep protected mode as the default until repeatable native evidence supports changing it. Track warehouse optimization errors separately for later answer-quality work. Follow with text companion release validation and packaging. Phase 8, 7C and 9 remain removed. No later phase started.
