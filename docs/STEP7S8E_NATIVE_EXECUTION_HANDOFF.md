# Akane 7S8E · Native CPU/Metal execution optimization

**PASS WITH LIMITATIONS for the investigation. Production adoption BLOCKED. Keep 512/256, six inference and six batch threads, Q8_0 K/V and Gemma 4096 / Qwen 2048. Zero deployed savings.**

The smaller microbatch completed the protected handoff with normal pressure and halved the reported Metal compute reservations. The worker correctly found that Pine cost $93 and left $7. The persisted public answer said “$7 over the budget” and omitted the other totals. This fails the accuracy gate. The original 512/256 control also had a failure. Pressure cancelled the worker during the first draw, then Gemma recovered and answered a new request. Neither configuration has sustained reliability evidence.

[Restart](STEP7S8E_RESTART.md) · [Progress](STEP7S8E_PROGRESS.md) · [Matrix](step7s8e/experiment-matrix.json) · [Commands and definitions](step7s8e/README.md) · [Verification](step7s8e/verification.txt) · [Updated roadmap](STEP7S8A_RUNTIME_BASELINE_HANDOFF.md#roadmap-and-exact-next-action)

## Checkpoints and scope

Started on main at `52ba22fa5634f3222da8dc44bda51ee1c8fa795e`, the C closing commit. C handoff `3298dd682197b186c49645c742d0a42371a176e3`, C evidence `dbf4bf07ab034c025e725cb94f2189080659b819`. E evidence `155a72b69589649b907621f4e1c70065ffc4adc4`. The application tree remained **59416aaae3698016f091f27eed3331a9f0b9e12b**. Resolve the final handoff and its log-only child using the commands at the end. No remote push.

- Preserved the two staged UI paths, eight working paths including both staged paths, 6,329 untracked and 34 collapsed ignored entries. The staged and working binary diff hashes, both inventory hashes and all 202 local asset checks matched the starting record. Exact values in [restart](STEP7S8E_RESTART.md). Only E documentation and diagnostics and the roadmap section of A changed.
- Clean tracked exports used linked existing GGUFs and private synthetic profiles. The shipping checkout never received the candidate. Reversed both export-only observer patches and the temporary application patch after verification. No remaining diagnostic modifications, model holders, live native owners, test listener, scheduler thread or active lease. No changes to settings, personal stores, identity, character, conversation, credentials, assets, UI or website.
- **7S8D SKIPPED BY USER** supersedes C's next-step plan. No backend or dependency change, weight conversion, cache precision sweep, pressure creation, simultaneous inference or later phase work.

## E1 · Native capabilities and settings

The [installed binding inventory](step7s8e/inventory.json) agrees with the [A host](step7s8a/inventory.txt) and [B operating policy](STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md). M3 Pro, six performance and six efficiency cores, 19,327,352,832 bytes unified, llama-cpp-python 0.3.38. File names and lengths match B. No new full-file hash pass before timing. The allowlisted settings output matched [A](step7s8a/config.json) byte for byte. Setting precedence stays AKANE-prefixed environment, bare environment, local override, applicable saved preference, then default or derivation. Independent local lazy worker, automatic and asynchronous delegation enabled. Default concurrency still enabled when eligible. Only disposable qualification profiles selected protected sequential mode. The explicit disable paths remain intact.

| Parameter | Before | EM candidate | Retained production |
| --- | --- | --- | --- |
| Gemma L1 | gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf, 4,215,695,776 bytes | Same | Same |
| Qwen L2 | Qwen3.5-9B-Q4_K_M.gguf, 5,680,522,464 bytes | Same | Same |
| Contexts and cache | 4096 / 2048, Q8_0 K and V | Same | Same |
| Logical batch / microbatch | 512 / 256 | 512 / 128 on matched protected sequential path only | 512 / 256 |
| Inference / batch threads | 6 / 6 | 6 / 6 | 6 / 6 |
| Execution | Metal, mmap, layers −1, flash, KQV and operation offload | Same | Same |
| Gemma protocol | Thinking off, ordinary 256, ack 64, synthesis 384 | Same | Same |
| Qwen protocol | Thinking on, 1024 including boundary, final 256, private 72 s, execution 120 s | Same | Same |
| Sampling, temperature / top-k / top-p / min-p / repeat | G 0.8 / 40 / 0.95 / 0.05 / 1.05, Q 1 / 20 / 0.95 / 0 / 1 with presence 1.5 | Same | Same |

Evaluation seeds 320 / 84121. No new user control. The [adapter](../app/ai/inference/model.py) requires Metal. In this binding −1 becomes the maximum signed 32-bit layer request. The observer checked mmap load mode and both offload flags on the binding, then queried live context, batch, microbatch and both thread counts. Native logs showed MTL0, flash enabled, Gemma 43/43 and Qwen 33/33 layers offloaded, KV on Metal and Qwen recurrent state on Metal. Some embedding tensors used CPU instead of CPU_REPACK. CPU output and compute buffers also remained. These observations establish layer placement and configured offloads. Per-operation placement, core affinity, graph splits, bandwidth and transient peaks remain unknown.

The pinned adapter checks cancellation at model parameters, weights and context, with progress and abort callbacks during construction. On close it requires a free native execution slot, clears prefix state, releases the sampler and closes the binding. Exact prefix and position checks permit Gemma reuse after successful suffix removal in scope. No Qwen cross-task donation. The measured backend graph reuse counter reached 1,116 on both completed B and EM worker generations even with zero prompt positions reused. No credible case emerged for split placement, reduced offload, disabling mmap or a new scheduler. Those experiments were **NOT RUN**.

## E2 · Does reducing the CPU thread count help?

[GT](step7s8e/GT.jsonl) halves both thread counts to test host overhead while leaving Metal work unchanged. Reused [G0](step7s8c/G0.jsonl) for the same five prompt digests, seed, outputs and matched six-token suffix. One new Gemma owner with additional 512 MiB screening headroom. Full contexts and sampling. All five generations stopped normally. Timings are seconds, throughput is tokens/s and memory is MiB.

| Gemma at 512/256 | G0 · 6/6 | GT · 3/3 |
| --- | ---: | ---: |
| Metal / CPU compute | 284.51 / 28.52 | 284.51 / 28.52 |
| Construct / close | 2.289 / 0.050 | 1.129 / 0.051 |
| Peak RSS / physical footprint | 4407 / 506 | 4411 / 500 |
| Entry pool / decline / pool about 2 s after close | 12985 / 3496 / 12579 | 12426 / 3126 / 12434 |
| Max pressure / swap growth / pageout growth | 1 / 0 / 1.297 | 1 / 0 / 0.156 |
| Short / long prefill | 932.43 / 927.36 | 935.18 / 927.50 |
| Short / long first draw | 0.899 / 2.022 | 0.894 / 2.021 |
| Short / long first public delta | 1.091 / 2.193 | 1.005 / 2.193 |
| Long decode / generation seconds | 28.17 / 2.625 | 28.67 / 2.614 |
| Warm / changed suffix public delta | 0.146 / 0.188 | 0.181 / 0.141 |

Both returned Violet, V24, Violet, Shelly and the correct two blue and three red pens for box 71. Both reused 796 positions on each suffix change and zero across sessions. GT matched 6/6 top IDs with zero measured target log-probability drift at the reported precision. Short/long lengths 821/1860. Long generation sampled just 18 positions. G0 included additional history probes after the matched turns. The owner lifetimes and file-cache conditions differ. The long first delta was identical to three decimals, warm results went in opposite directions and reservations did not move. **Retain six/six.** No credible host-thread benefit to pursue in another Qwen trial. Qwen thread changes **NOT RUN**.

## E3 · Requalification under natural headroom

[EC](step7s8e/EC.jsonl) and [EM](step7s8e/EM.jsonl) each ran once using the same observer and [G6 B seating request](../scripts/native_step7s5g6.py). The user requires 14 seats, at most $100 including delivery, all totals and the winning margin. Cedar costs $72 but seats only 12. Pine costs $93 with $7 left. Oak costs $103, over budget by $3. The application chose the route. In both trials the observer verified the exact current-user source, request, turn, task, profile and conversation incarnation. Dispatch waited for the complete two-row acknowledgment linked to the same task. The authorization digest and rendered route, acknowledgment and worker digests match the [successful B journey](step7s8b/measurements.jsonl).

- EC used stock code. Pressure 2 stopped the worker after one native draw, zero credited private positions and zero final positions. No finding, receipt, commit, pin or consumption. A subsequent ordinary request received Sheldon. Same-store reopen matched four messages at revision 2 and no pending work.
- The initial [EM comparison check](step7s8e/preflight.json) read 10,828 and 10,552 MiB. Both readings passed the usual worker entry policy but missed the advance 11,000 MiB experimental starting screen. No load. At the user's request, [one separate recheck](step7s8e/recheck.json) saw 12,583 and 12,663 MiB, pressure 1, flat paging and both holders clear. The independent trial preflight checked again. The screen never changed a production threshold.
- EM ran the same [private selector](step7s8c/diagnostic-only.patch) as [C GI](step7s8c/GI.jsonl), with identical hashes on all three candidate application files. The observer did not override microbatch, contexts or policy. Qwen entered with 1,922 MiB more pool than EC. The full protocol reached its application boundary at 49.019 s, with 1,023 private draws plus boundary and 97 final positions. The validated finding matched B byte for byte. It selected Pine and stated a $7 surplus. The worker omitted Cedar's dollar total, which was present in the request. Both B and EM have that worker-level omission.
- A new Gemma owner evaluated the entire 1,319-position synthesis prompt. One archive, pin, continuation commit and consumption. **The public reply was wrong.** “Pine seats qualify. The total for Pine is $93, and the winning margin is $7 over the budget.” The direction contradicts the budget and worker finding. Cedar and Oak totals are absent. The ordinary follow-up returned Moss. Reopening the same store after shutdown matched all five messages, one receipt, one continuation, zero pending, zero approvals at revision 2. This includes the inaccurate answer. No storage integrity failure.
- B's correct public synthesis had 1,307 input positions and sampled 96 positions. EM's rendered synthesis digest differs despite the identical worker finding and it sampled only 25 positions. The exact source of that prompt difference was not isolated. This prevents a causal claim about arithmetic, response length or end-to-end speed. It does not excuse the failed gate. No partial adoption or regeneration.

### Allocation and execution evidence

[7S8C](STEP7S8C_RUNTIME_OPTIMIZATION_HANDOFF.md) isolated the graph change. The E trials reproduced the reservations. Gemma attention remains 34 + 85 MiB with 4.06 + 5.31 rotations. Qwen attention 34, recurrent state 50.25 and rotation 2.12 MiB. CPU output 1.00 and about 0.95 MiB.

| Reservation in MiB | Before and retained 512/256 | EM 512/128 | Difference |
| --- | ---: | ---: | ---: |
| Gemma Metal / CPU compute | 284.51 / 28.52 | 142.26 / 14.26 | −142.25 / −14.26 |
| Qwen Metal / CPU compute | 259.51 / 17.01 | 129.76 / 8.51 | −129.75 / −8.50 |

The arithmetic differences sum to 272 MiB Metal and 22.76 MiB CPU across separate owners. No simultaneous residency measurement. In C the 256/128 alternative gave no additional reserve reduction and lower long prefill. At Q8_0, 512/128 matched all six teacher-forced top IDs and target log probabilities per role to recorded precision. Long prompt throughput fell from 927 to 895 for Gemma and 301 to 300 for Qwen. C's abbreviated reasoning screens hit the longer diagnostic's final cap. They cannot qualify the full reasoning path. No new numerical equivalence claim for private reasoning or synthesis.

One observation per journey. B and EC represent the unchanged retained settings. GI is preserved exactly as a failed attempt. The initial and restored Gemma owners are distinct. Guarded load includes construction. Entry uses the last check before the constructor starts. Memory columns in MiB refer to observed process peaks or host readings over each guard interval. Pressure, swap growth and pageout growth start from that interval's guard readings. Pool decline measures entry minus minimum, including entry. Margins are relative to the applicable entry floor and 1,536 running reserve.

| Trial and owner | Construct / guarded load / close s | RSS / footprint | Entry / margin | Decline / reserve margin | Min OS % | Max pressure / swap / pageouts |
| --- | --- | --- | --- | --- | ---: | --- |
| B Gemma | 2.726 / 3.313 / .101 | 4359 / 497 | 13119 / +5951 | 3254 / 8329 | 55 | 1 / 0 / .156 |
| B Qwen | 4.178 / 5.024 / .065 | 5003 / 415 | 13088 / +3872 | 6032 / 5520 | 39 | 1 / 0 / .047 |
| B restored | 2.233 / 3.052 / .092 | 4276 / 553 | 12878 / +5710 | 3339 / 8002 | 53 | 1 / 0 / 2.813 |
| GI Gemma | 1.176 / 1.398 / .071 | 4372 / 481 | 11624 / +4456 | 2924 / 7163 | 49 | 1 / 0 / 0 |
| GI Qwen | 2.609 / 2.749 / .033 | 3883 / 366 | 9964 / +748 | 5418 / 3010 | 25 | 2 / 0 / .281 |
| EC Gemma | 2.362 / 2.614 / .052 | 4380 / 494 | 11898 / +4730 | 4252 / 6110 | 43 | 1 / 0 / 2.922 |
| EC Qwen | 2.696 / 2.910 / .037 | 5598 / 367 | 10674 / +1458 | 5782 / 3356 | 27 | 2 / 0 / .891 |
| EC restored | 2.220 / 2.463 / .051 | 2626 / 505 | 8911 / +1743 | 2119 / 5256 | 38 | 1 / 0 / .359 |
| EM Gemma | 1.086 / 1.228 / .044 | 4445 / 480 | 12757 / +5589 | 2930 / 8291 | 55 | 1 / 0 / 0 |
| EM Qwen | 2.700 / 2.839 / .032 | 3994 / 404 | 12596 / +3380 | 5425 / 5635 | 40 | 1 / 0 / .125 |
| EM restored | 2.283 / 2.446 / .046 | 3533 / 530 | 7328 / +160 | 0 / 5792 | 41 | 1 / 0 / .188 |

EM's restored owner entered during reclamation. Pool then rose above entry even during construction. Zero measured decline here cannot imply a cost-free model. RSS includes file mappings, footprint is an OS charge, and the host pool includes active, inactive, speculative and free pages. They overlap with each other and the reported reservations. Sampling can miss transient peaks.

| Metric | B stock | EC stock | GI smaller | EM smaller |
| --- | ---: | ---: | ---: | ---: |
| Acknowledgment prefill / decode tokens/s | 824 / 10.19 | 898 / 16.28 | 922 / 18.13 | 929 / 18.68 |
| Ack draw / generation s | .981 / 3.460 | .780 / 2.376 | .759 / 2.193 | .754 / 2.146 |
| HTTP first delta s | 6.061 | 3.803 | 3.419 | 3.339 |
| Qwen prefill / decode tokens/s | 243 / 18.14 | 316 / — | 304 / 20.20 partial | 283 / 20.14 |
| Qwen first draw / generation to stop s | 1.162 / 62.892 | .859 / .859 | .895 / 8.863 | .882 / 56.487 |
| Private / final positions excluding boundary | 1023 / 97 | 0 / 0 | 161 / 0 | 1023 / 97 |
| Foreground restoration s | 3.176 | 2.535 | refused | 2.522 |
| Observed public continuation s | 85.658 | — | — | 68.405 incorrect |
| Subsequent HTTP first delta / completion s | 3.049 / 3.162 | 1.343 / 1.818 | — | 1.480 / 1.623 |

EC and GI times end at cancellation. Worker draws are private. HTTP first delta includes route and ack processing. Backend prompt timing differs from asynchronous Python eval. Public continuation time starts at the original request. No general speedup or percentile estimate. B had additional asynchronous probes near generation. The 0.464 s difference in HTTP first delta between EC and EM comes from just one observation of each with different host and file-cache conditions. B and EM completed the same 1,121 worker draws but shared neither identical host state nor instrumentation.

## E4 · Loading and recovery

[Resources](../app/ai/inference/resources.py) and [session](../app/session.py) keep the B allowances of 5,632 and 7,680 MiB plus one 1,536 MiB reserve. Entry floors 7,168 and 9,216 MiB. The 512 MiB post-weight allowance is inside the cold estimate. Availability minimum 10%, pressure 1 for cold or worker work with swap/pageout growth limits 0/8 MiB. Resident foreground permits pressure 1 or 2 and 32/32. Invalid readings fail closed. No relaxation or new delay.

The sequential lease closes and detaches Gemma, verifies release, then admits Qwen. The worker unloads before the fresh holder and entry checks for Gemma even on cancellation. All 14 holder events in each journey and all seven in GT were clear. Cold acquisition and restoration use fresh model objects, even when a file may be warm. Neither integrated trial kept a warm Qwen. No overlapping leases or unnecessary intermediate reloads observed. Removing either ownership transition would require a different residency policy.

| Worker release | Pool about +0.02 / +0.12 s | Actual restore entry after close | Pool near +0.53 s |
| --- | --- | --- | --- |
| B | 7665 / 7665 | +.253 s, 12878, accepted | 12881 |
| GI | 4580 / 4582 | +.152 s, 4583, pressure 2 denied | 9668 |
| EC | 4936 / 4950 | +.153 s, 8911, pressure 1 accepted | 10166 |
| EM | 7327 / 7327 | +.149 s, 7328, pressure 1 accepted | 12687 |

- EC saw pressure 2 with 27% available and 4,892 MiB in the pool. It signalled cancellation at t=16.182 and the generation ended about 494 ms later. Native close took 37 ms. The +.118 s reading still showed pressure 2. About 35 ms later the fresh entry reading passed. In EM the comparable admission was only 160 MiB above the required floor. Some later probes overlapped new construction. These observations show why a fixed sleep or return from close cannot establish readiness.
- GI's +.536 s recovery did not authorize the preceding denial. The 1.5 s capacity-only wait in up to 0.1 s steps cannot override pressure. Cold load deadline remains 20 s. On failed restoration the foreground enters restore_failed. A later reservation at least five seconds after failure can attempt fresh admission outside shutdown/reset. There is no automatic reload at five seconds. The separate 60 s worker cooldown concerns non-cancellation cold-start failures.
- The [new deterministic check](step7s8e/test_recovery.py) exercised release before restore, an early blocked draft despite a recovered reading, renewed pressure denial exactly when eligible, another five-second deferral and a healthy ordinary turn. The original task remained cancelled, neither draft entered history, and reopened storage held four correctly attributed messages and no recoverable finding. The existing application supports recovery. The live EC recovery was immediate. A later weighted request after a real failed restore remains **NOT RUN**. No narrow lifecycle defect demonstrated.
- Constructor variation exceeded the measured native close cost. No cache flushing or proof of disk-cold reads. EC and EM started with about 4,825 and 6,461 MiB of host file-backed pages, respectively. Before and after EC, occupied compressor pages represented 2,750 and 4,584 MiB versus 2,598 and 2,859 around EM. The OS and other processes contribute. No per-model attribution. Preserve all admission and cancellation checks.

## E5–E6 · Capacity and decision

Use [C's independent context results](STEP7S8C_RUNTIME_OPTIMIZATION_HANDOFF.md#c6c8--independent-context-gates-and-private-capacity) and [fit ledger](step7s8c/fit.jsonl). No new context trial. The [settings probe](step7s8e/inventory.json) showed that increasing either context, or both, makes the default local pair unqualified, turns off derived deliberate reasoning, changes 120 s to 75 s and exceeds current overlap size limits. The following benefits require explicit protocol qualification.

1. Qwen 4096 kept the full 1,024 private positions on the 1,099-position sizing case versus 693 at 2048. Attention grew 34 MiB, recurrent state stayed at 50.25, compute increased 1 MiB on each backend. C QX completed a normal-size task with a diagnostic acquisition override. It did not generate the larger task.
2. Gemma 8192 fitted and answered the 202-box case and retained six history sheets instead of four. Attention increased 119 MiB and compute about 8 MiB on each backend. Long prefill fell to 827 from 927 tokens/s. No demonstrated accuracy gain on the shared history probe.
3. The hypothetical combined Metal difference is 272 − 34 − 119 − 1 − 8 = 110 MiB if independent effects add. Joint allocation, interaction with microbatch and physical savings remain unmeasured. **Combined expansion NOT RUN.** No savings qualified to spend. Keep 1024 private positions and 72/120 s deadlines. No longer reasoning trial.

Retain original contexts, six threads each and 512/256. The reduced graph gave a real reservation improvement and one full mechanical journey. It failed a mandatory answer gate and would add a second execution configuration with special selection and restoration logic. One completed handoff cannot establish a reliability improvement. Keep both EC and GI stops alongside EM for future analysis.

## E7 · Verification and verdicts

[Fresh verification](step7s8e/verification.txt) covered configuration precedence and disable controls, native settings and prefix invalidation, lazy and independent ownership, scheduler, cancellation, deadlines, pressure, recovery, task authorization, delivery, continuity and L3 compaction. Tracked focused 203 tests and 50 subtests, maintained supplementary 249 and 39, isolated candidate 213 and 50 including ten selector cases. All passed. All 17 frontend checks passed. Fresh collection 332 tracked and 1,070 maintained. The 10 E and 13 C evidence tests passed separately. A replay helper initially passed a keyword-only pool field positionally. Corrected that diagnostic and replayed unchanged readings. All 248 accepted checks and the one E denial agreed.

[Reused A full runs](step7s8a/regression.txt) on byte-matched app, scripts and test exports, 332 + 215 subtests, 1,070 + 464 and nine G.3 checks. Rechecked A's original comparisons, including 134 ordered B/D/F records, 20 durable references, native outputs, token counts and fixed prompts. The unchanged shipping tree allowed reuse of the full suites. No expectations were regenerated. Engineering gates do not score the public answer as correct.

| Area | Verdict | Reason |
| --- | --- | --- |
| CPU/Metal capability inventory | PASS WITH LIMITATIONS | Live dimensions, thread counts, layers and allocations verified. Per-operation placement unknown |
| Execution performance | PASS WITH LIMITATIONS | Matched thread subset, different host conditions and incomplete control |
| Compute-buffer optimization | PASS WITH LIMITATIONS | Smaller graph reproduced in both roles, no deployment |
| Resource recovery | PASS WITH LIMITATIONS | EC fresh admission and deterministic denial/retry passed. Live deferred case open |
| Context capacity | PASS WITH LIMITATIONS | C capacity evidence and fresh eligibility check. New expansion NOT RUN |
| Numerical fidelity | PASS WITH LIMITATIONS | Fixed suffix agreement only. Public synthesis failed functional fidelity |
| Protected sequential execution | ISSUES | EC cancelled. EM delivered an incorrect public answer |
| Engineering regression | PASS | Fresh targeted and evidence checks plus unchanged full-run references |
| Production readiness | BLOCKED | No candidate met every mandatory gate. Shipping reliability remains unresolved |
| **Overall 7S8E** | **PASS WITH LIMITATIONS** | Investigation complete. Production unchanged |

## Restart and 7S8F plan only

From the checkout run the following to identify the handoff and closing child. Verify the app tree and [restart fingerprints](STEP7S8E_RESTART.md), then use [offline checks](step7s8e/README.md#offline-checks). No 7S8E trial is pending. Restart records contain exact commands, trial snapshots and original setup. Do not retry these IDs.

```sh
handoff=$(git log -1 --format=%H -- docs/STEP7S8E_NATIVE_EXECUTION_HANDOFF.md)
echo "$handoff"
git rev-list --first-parent --reverse "$handoff"..HEAD | head -1
git rev-parse HEAD HEAD:app
```

Keep [H01, T05, J04 and the other open issues](STEP7S5_ISSUES.md) open. The public direction error also reinforces the coverage concern in J06. 7S7 remains suspended.

1. In separately authorized 7S8F start with the unchanged tuple, both pressure histories and E's public fidelity counterexample. First replay incremental Qwen admission while Gemma is resident, release failures, fresh restoration, cancellation and fallback paths offline. Preserve independent authorization, single consumption, drafts and cold reopening. Do not assume automatic sequential fallback.
2. Only under independently safe admission, measure actual paired peak and stable pressure, swap, pageouts, Metal contention, prompt and decode latency, foreground first delta, cancellation, idle eviction and recovery. Compare matched sequential work and guard every transition. Stop on first unsafe reading. Never add separate RSS peaks or subtract a projected graph saving from the policy.
3. Score worker and public answers separately against fixed keys. Capture privacy-safe synthesis prompt differences. Keep the smaller graph experimental until accuracy and resource gates both pass. Defer retrieval to G and sustained reliability to H. Return to 7S7 after H.

**Stop at 7S8E.**
