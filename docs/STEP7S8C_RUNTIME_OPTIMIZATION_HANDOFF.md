# Akane 7S8C · Native runtime optimization

**PASS WITH LIMITATIONS for the investigation. Production change BLOCKED. Retain 512/256 and Q8_0 K/V at Gemma 4096 and Qwen 2048.** A smaller microbatch halved both reported Metal compute reservations. On the only end-to-end trial of that candidate the worker guard cancelled reasoning at pressure level 2 and fresh Gemma restoration was denied. No partial answer escaped. The profile reopened cleanly. Production is unchanged. The test does not establish that the microbatch caused pressure.

[Restart](STEP7S8C_RESTART.md) · [Progress](STEP7S8C_PROGRESS.md) · [Reproduction and definitions](step7s8c/README.md) · [Verification](step7s8c/verification.txt)

Final evidence commit `dbf4bf07ab034c025e725cb94f2189080659b819`. Final application tree **59416aaae3698016f091f27eed3331a9f0b9e12b**. Resolve the handoff with `git log -1 --format=%H -- docs/STEP7S8C_RUNTIME_OPTIMIZATION_HANDOFF.md` and the closing logs with `git log -1 --format=%H -- docs/STEP7S8C_RESTART.md`. [Restart](STEP7S8C_RESTART.md) records the immutable handoff ID and how to resolve its immediate child.

## Baseline and scope

Initial main `c750363e39af895fcca094be1d880a9640a7e21e`, following [B handoff](STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md) `6423716f91d0426004199ef7f10469c893240b9f` and evidence `79d94fcb0c3b61ef265fa81c93cac646ffb0e083`. Initial app `59416aaae3698016f091f27eed3331a9f0b9e12b`. Reused [A](STEP7S8A_RUNTIME_BASELINE_HANDOFF.md) and B controls. Before work the two staged UI paths, eight working paths, 6,329 untracked, 34 collapsed ignored entries, both diff fingerprints, inventory hashes and 202 asset checks all matched. Experiments ran in a clean linked export with disposable synthetic stores. Local commits only. Final scope check against c750363 reproduced all four fingerprints and all 202 asset checks. No changes to character, conversation, Celestial AI Companion, UI, website, assets, model files, credentials or personal storage.

[Configuration](step7s8a/config.json) reproduced byte for byte. [Capabilities](step7s8c/capabilities.json) records current host, pinned binding, file names and byte lengths, and sampling equality with B. Existing Apple M3 Pro, 18 GiB unified memory, llama-cpp-python 0.3.38, Metal mmap, GPU request −1, KQV and operation offload, flash enabled, six threads each for inference and batch work. Independent local lazy worker, automatic and asynchronous delegation enabled. Only qualification profiles selected protected sequential mode.

| Starting parameter | Gemma | Qwen |
| --- | --- | --- |
| GGUF | gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf | Qwen3.5-9B-Q4_K_M.gguf |
| Bytes | 4,215,695,776 | 5,680,522,464 |
| Context, K/V, batch/micro | 4096, Q8_0/Q8_0, 512/256 | 2048, Q8_0/Q8_0, 512/256 |
| Thinking and outputs | Off, 256 ordinary / 64 acknowledgment / 384 synthesis | On, 1024 including boundary / 256 final, private 72 s / execution 120 s |
| Temperature, top-k, top-p, min-p, repetition | 0.8, 40, 0.95, 0.05, 1.05 | 1, 20, 0.95, 0, 1, presence 1.5 |
| Evaluation seed | 320 | 84121 |

## C1–C2 · What could be tested

The installed binding clamps batch to context and microbatch to batch. It passes explicit type_k and type_v into the native context. Native queries confirmed effective dimensions for every successful construction. The Metal library contains flash and vector specializations at K/V head widths 256 and 512 for F16, Q8_0, Q4_0 and other single types including Q4_1 and Q5 variants. Quantized V requires flash. No clear installed mixed Q8_0/Q4_0 kernel contract. **Mixed blocked**, no risky trial or CPU fallback. Other untested types remain unqualified. [Screen code](step7s8c/run.py) checks actual KV labels, device and layer placement (43/43, 33/33), flash and compute reports. The reported CPU graph and output buffers are expected. Per-operation GPU placement and transient graph high water remain unknown.

The binding exposes full SWA and sequence position/removal APIs. Gemma shares KV in 18 layers. Four global and 20 local layers allocate full cells even with 512-token local attention. Qwen uses eight attention layers and a single recurrent state slot across the hybrid model. Quantized controls show Hadamard rotation allocations. F16 lacks those reported buffers. Do not assume that rotations are optional for quantized types. Requested context multiples were observed exactly in the native API. Nonaligned sizes and unsupported model-format combinations were not probed. No reliable graph node or split counts in the filtered logs.

[Matrix](step7s8c/experiment-matrix.json) and [method](step7s8c/README.md) were anchored to B's owner, monitors and holder checks. Every changed tuple received independent headroom. Compute and Q4_0 added 512 MiB, F16 added 768, expanded context added 1,024. These increments apply at entry and again as remaining headroom after weights, never added twice at one boundary. The ordinary reserve, cold and worker pressure 1 with 0/8 MiB swap/pageout limits, resident foreground pressure 1 or 2 and 32/32, 10% floor, invalid-counter rejection, deadlines, cancellation, exclusivity, verified release, fresh restoration, cooldown, deferred recovery and shutdown stayed active. No cache flush, manufactured pressure, forced concurrency, repeated load to replace a result or new runtime.

## Reading the measurements

One sample per screen tuple in fixed order. The Gemma screen used one isolated lease with synthetic conversations. Public delta times start at interaction streaming and exclude transport. Qwen screens kept thinking on with a diagnostic 48-position private window and an unchanged 256-position final cap. Only integrated runs exercised the full automatic worker protocol. Workloads share seeds and rendered digests. IDs 0, A and B are original-context Q8_0 compute comparisons. F and L isolate cache type at 512/128. X changes only context against the 512/256 control. Measurements include observer cost, host drift, file-cache warmth and potential first-use kernel effects. No significance or tail claims.

All memory values are MiB. The first table separates attention pools (Gemma global/local), state, rotations and graph reservations. The second shows independent process and host views, including guarded phase minima relative to the applicable entry or 1,536 running floor. The last column uses the sample targeted at two seconds after close. No restoration in isolated screens. Reported reservations, RSS, physical footprint and host pool are overlapping measurements. No sum is a physical allocation or guaranteed reclaimed amount.

Performance uses backend prompt throughput in tokens/s, Python eval wall seconds, first native draw, decode tokens/s, generation time and interaction delta. Python eval can return before Metal work finishes. Short/long are Gemma 821/1860 positions and Qwen 272/739. Warm is a shared-history suffix on Gemma and repeated seating on Qwen. Teacher drift uses six fixed suffix positions at the longer prompt against that role's Q8_0 control. It reports matching argmax count and mean/max absolute target natural-log-probability shift.

### Gemma · matched single-owner observations

| ID | Context | Batch / micro | K and V | Attention | State | Rotation | Metal / CPU compute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 4096 | 512 / 256 | q8_0 | 34.00 / 85.00 | — | 4.060 / 5.310 | 284.51 / 28.52 |
| GA | 4096 | 512 / 128 | q8_0 | 34.00 / 85.00 | — | 4.060 / 5.310 | 142.26 / 14.26 |
| GB | 4096 | 256 / 128 | q8_0 | 34.00 / 85.00 | — | 4.060 / 5.310 | 142.26 / 14.26 |
| GF | 4096 | 512 / 128 | f16 | 64.00 / 160.00 | — | — | 142.26 / 14.26 |
| GL | 4096 | 512 / 128 | q4_0 | 18.00 / 45.00 | — | 4.060 / 5.310 | 142.26 / 14.26 |
| GX | 8192 | 512 / 256 | q8_0 | 68.00 / 170.00 | — | 4.060 / 5.310 | 292.51 / 36.52 |

| ID | Load s | Peak RSS / footprint | Entry margin | Pool decline | Reserve margin | OS min % | Pressure | Swap / pageouts | Close s | Pool +2 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 2.289 | 4406.55 / 505.74 | 5817.12 | 3495.91 | 7953.22 | 53 | 1 | 0.000 / 1.297 | 0.050 | 12579.17 |
| GA | 0.578 | 4487.12 / 486.96 | 5027.61 | 2852.61 | 8319.00 | 55 | 1 | 0.000 / 0.312 | 0.047 | 12739.09 |
| GB | 0.583 | 4484.14 / 482.22 | 5063.16 | 2859.50 | 8347.66 | 55 | 1 | 0.000 / 0.047 | 0.052 | 12756.80 |
| GF | 2.352 | 4449.67 / 581.88 | 3747.52 | 4387.36 | 5760.16 | 41 | 1 | 0.000 / 4.469 | 0.052 | 10878.20 |
| GL | 0.727 | 4415.33 / 432.41 | 3063.27 | 2681.59 | 6525.67 | 45 | 1 | 0.000 / 0.250 | 0.052 | 11178.61 |
| GX | 2.341 | 4506.84 / 626.36 | 3338.97 | 3919.42 | 6075.55 | 42 | 1 | 0.000 / 1.625 | 0.055 | 11716.17 |

| ID | Prefill short / long | Long eval s | Draw short / long s | Long decode | Long total s | Warm reused | Warm draw s | Warm delta s | Top matches / mean / max drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 932.43 / 927.36 | 1.884 | 0.899 / 2.022 | 28.17 | 2.625 | 796 | 0.077 | 0.146 | 6 / 0.000 / 0.000 |
| GA | 883.37 / 895.43 | 1.955 | 0.991 / 2.092 | 33.63 | 2.598 | 796 | 0.074 | 0.143 | 6 / 0.000 / 0.000 |
| GB | 860.99 / 873.29 | 2.008 | 0.993 / 2.146 | 34.24 | 2.642 | 796 | 0.074 | 0.144 | 6 / 0.000 / 0.000 |
| GF | 436.15 / 850.25 | 2.066 | 1.899 / 2.206 | 30.04 | 2.772 | 796 | 0.074 | 0.249 | 6 / 0.024 / 0.079 |
| GL | 373.78 / 884.95 | 1.977 | 2.211 / 2.119 | 31.49 | 2.658 | 796 | 0.136 | 0.206 | 6 / 0.073 / 0.210 |
| GX | 845.65 / 827.06 | 2.129 | 0.988 / 2.265 | 28.02 | 2.872 | 796 | 0.081 | 0.158 | 6 / 0.000 / 0.000 |

### Qwen · matched single-owner observations

| ID | Context | Batch / micro | K and V | Attention | State | Rotation | Metal / CPU compute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q0 | 2048 | 512 / 256 | q8_0 | 34.00 | 50.25 | 2.120 | 259.51 / 17.01 |
| QA | 2048 | 512 / 128 | q8_0 | 34.00 | 50.25 | 2.120 | 129.76 / 8.510 |
| QB | 2048 | 256 / 128 | q8_0 | 34.00 | 50.25 | 2.120 | 129.76 / 8.510 |
| QF | 2048 | 512 / 128 | f16 | 64.00 | 50.25 | — | 129.76 / 8.510 |

| ID | Load s | Peak RSS / footprint | Entry margin | Pool decline | Reserve margin | OS min % | Pressure | Swap / pageouts | Close s | Pool +2 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q0 | 2.639 | 5621.47 / 404.94 | 3558.59 | 6416.14 | 4822.45 | 35 | 1 | 0.000 / 2.328 | 0.041 | 11965.31 |
| QA | 1.105 | 5642.98 / 407.05 | 2144.09 | 6167.33 | 4168.77 | 32 | 1 | 0.000 / 0.344 | 0.041 | 11991.36 |
| QB | 0.771 | 5725.45 / 403.80 | 2262.08 | 6538.44 | 3915.64 | 32 | 1 | 0.000 / 0.594 | 0.041 | 11801.53 |
| QF | 2.805 | 4302.67 / 426.33 | 1437.38 | 5656.00 | 4229.38 | 32 | 1 | 0.000 / 0.672 | 0.031 | 11960.95 |

| ID | Prefill short / long | Long eval s | Draw short / long s | Long decode | Long total s | Warm reused | Warm draw s | Warm delta s | Top matches / mean / max drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q0 | 285.11 / 301.01 | 1.561 | 0.873 / 2.361 | 12.99 | 25.61 | 0 | 0.851 | — | 6 / 0.000 / 0.000 |
| QA | 267.49 / 299.72 | 1.991 | 0.927 / 2.388 | 13.18 | 25.31 | 0 | 0.883 | — | 6 / 0.000 / 0.000 |
| QB | 259.58 / 278.04 | 2.152 | 0.949 / 2.582 | 13.25 | 25.38 | 0 | 0.868 | — | 6 / 0.000 / 0.000 |
| QF | 240.47 / 297.55 | 1.978 | 1.054 / 2.371 | 15.83 | 8.310 | 0 | 0.859 | — | 6 / 0.011 / 0.025 |

## C3–C5 · Compute, precision and prefix decisions

**512/128 wins the protected screen for both roles.** At fixed context and Q8_0 it reduces Gemma graph reservation by 142.25 MiB Metal and 14.26 MiB CPU, Qwen by 129.75 and 8.50. The hypothetical sum of the Metal differences is 272 MiB, with 22.76 MiB separately on CPU. The models never overlapped. Halving the logical batch as well gave no additional reported saving and lower long prefill on both. Compute variants A and B had the same six top IDs and normalized target log probabilities as the original microbatch to the recorded precision. Both reproduced the control answers and stop patterns. That is limited evidence of fidelity on these probes.

- Gemma long prefill went from 927 to 895 tokens/s and first draw from 2.022 to 2.092 s. First public delta went from 2.193 to 2.163 s. The short prompt went from 1.091 to 1.060 s for the first public delta. Tiny answers make decode particularly noisy. No broad speedup claim.
- Qwen short prefill went from 285 to 267 tokens/s, long from 301 to 300. First draws moved from 0.873/2.361 to 0.927/2.388 s. Eval wall time alone suggests a bigger loss on long input, but prompt evaluation can be asynchronous. The worker's first draw is private. Only the later synthesized answer is public.
- G0/GA/GB answered violet from the user and V24 from the prior assistant, kept the color after changing the suffix, offered one tortoise name and correctly counted two blue and three red pens for box 71. The automatic spoken protocol replied directly. Q0/QA/QB selected Pine at $93 with $7 left on both seating passes. All three longer worker diagnostics **failed** to finish JSON at the 256 final cap after 47 private positions plus boundary. No partial result was accepted. Screen failure is preserved separately from production qualification.
- GF used 224 MiB of attention instead of 119 and omitted the two reported rotation buffers. GL used 63 MiB, saving 56, with rotations retained. GF and GL both passed the matched factual probes. GL changed “Shelly” to “Rocky”, also valid. Its first short draw was 2.211 s versus GA 0.991 s, its warm draw 0.136 versus 0.074. First-use cost may include kernel compilation. GL had the largest numerical drift. The benefit is small next to the graph change and evidence on wider quality is missing.
- QF attention increased from 34 to 64 MiB while state held at 50.25. The 2.12 MiB rotation line disappeared. QF produced valid JSON on the longer diagnostic but treated distractor rows as quantities, reporting $1,878 instead of $17 with $3 left. Its shorter completion time reflects a different answer length. Six matching top IDs did not guarantee task fidelity. The common failure under a deliberately abbreviated private window cannot isolate a systematic cache effect. No F16 adoption. QL deferred. At the observed cell sizes Q4_0 would project to about 18 MiB, only 16 saved, with no demonstrated state benefit or quality assurance. No Qwen Q4_0 support claim.
- Prefix checks used actual scope, exact token equality, native position range and successful suffix removal. Gemma evaluated 821/821 initially, 23/819 and 24/820 on the two shared-history changes (796 reused), then 790/790 in another session. No borrowed history crossed the session boundary. No restoration reused a previous owner's tokens. Qwen retained zero across repeated tasks. Existing native tests separately exercise changed profile, incarnation, reserve, grammar, context replacement, failed trimming and cancellation. A format switch permits at most an exact allowed static anchor, never incompatible dynamic tokens. No persistent KV cache or new authority path.

## C6–C8 · Independent context gates and private capacity

**Gemma 8192** doubled allocated cells for both global and local pools to 68 + 170 = 238 MiB. This realizes A's full-cell projection. Compute grew by 8 MiB on each backend, rotations unchanged. At matched batch 512/256 box prefill was 827 versus 927 tokens/s and first draw 2.265 versus 2.022 s. A larger live history has a measurable cost.

[Fit evidence](step7s8c/fit.jsonl) and actual controls agree. The 202-box prompt failed before generation at 4096 with 3912 + 256 required. GX answered box 201 correctly (six blue, one red), with first delta 4.410 s and total 4.878 s. A six-exchange conversation retained sheets 0, 3, 4, 5 at 4096 and all six at 8192. Both recovered “amber”. Input grew from 3,238 to 4,458 positions, first delta 3.607 to 5.674 s. The larger context improved history coverage. This fixture established no improvement in answer accuracy. A 515-box input was refused without sampling at both sizes. Warm reuse survived the expanded context.

**Qwen 4096** on [QX](step7s8c/QX.jsonl) kept the actual worker protocol and 512/256 by changing only the diagnostic lazy-owner context, with an increased policy estimate. The Gemma owner remained at its original 4096. Compared with the matched B seating journey, Qwen attention rose from 34 to 68 MiB and state remained 50.25 MiB. Total attention plus recurrent reservation 118.25, as projected. Rotation held at 2.12, Metal and CPU compute rose by 1 MiB each. Constructor 2.983 s, peak RSS/footprint 4297/445 MiB, guarded pool decline 6001, entry and reserve margins +1557/+4260, minimum availability 32%, pressure 1, swap +0 and pageouts +1.641. Native close 0.031 s. The full seating answer completed and Gemma restored, consumed once, answered “Moss” and reopened with five messages and no pending work.

With 1,024 private and 256 final positions the arithmetic input ceilings are 768 and 2,816 positions. Existing worker limits further cap rendered prompts at 2,048 and task/source at 1,024 tokens each, plus character and authorization constraints. The 88-row synthetic source (906 bare, 1,099 rendered) reduced available private space to 693 on the 2048 renderer. The expanded owner fitted all 1,024 on the actual native fitter. That larger task was fitted only. The integrated 272-position seating task used 1,023 private draws, one boundary and 97 final positions, completing in 58.197 s. No claim of production accuracy on larger sources. The 108-row sizing probe exceeds the normal bare task cap.

Keep the original context pair. Either setting change would also change the default qualified reasoning and execution path and disallow current overlap eligibility. GX had slower matched prefill, QX demonstrated added fit but only one original-size question actually executed, and their combination remains untested. Qwen 8192 deferred. No quality or guard inference from advertised training limits.

**Longer thinking deferred.** QX transitioned at 50.109 s. Its aggregate decode rate of 19.54 tokens/s implies roughly 105 s for 2,048 private positions alone. At 17–19 tokens/s the estimate is 108–120 s, before prefill and final generation. At a slower 13 tokens/s it would be about 158 s. The existing 72 s private limit would need over 28.4 tokens/s before overhead. A 4,096-position worker could theoretically fit 1,792 input positions with 2,048 private and 256 final. A 4,096 private budget cannot fit there and would require roughly 210–315 s at the observed rates on a larger context. Longer execution would also prolong foreground parking. Keep the 1,024/256 and 72/120 caps, sampled/budget/deadline boundary handling, final validation, cancellation and release. No extra reasoning trial or deadline extension. Cancellation behavior has deterministic coverage, no live cancellation latency bound from these clean runs.

## C9–C11 · Selection and actual qualification

Five screen constructions for Gemma and four for Qwen, one independent GX, three exclusive ownership intervals in QX and two in GI. **15 actual constructions.** GI's rejected fresh restoration never began construction. No successful-run selection. Full default reasoning was exercised on QX and attempted on GI. The 48-position screen is a diagnostic for workloads and numerical comparisons, not a production reasoning test.

The only proposed integration selected 512/128 on the qualified sequential, deliberate, local path, retaining 512/256 elsewhere. The [temporary diff](step7s8c/diagnostic-only.patch) is evidence of a rejected candidate. It was applied only to an export and verified by SHA-256 against the [GI ledger](step7s8c/GI.jsonl). The observer did not override constructor arguments, admission or contexts in GI. After the conservative screens confirmed lower graph reservations and identical KV/state, GI used the **original unmodified policy values**. No alternate owner or fallback.

### Before, finalist and selected production settings

The final column for each role below uses the previously measured shipping baseline. With identical application and bindings, these are reused measurements, not a new post-selection benchmark. All three columns use the real G6 B task. The route, acknowledgment and worker input digests match. Synthesis and follow-up prompts can change with the answer. “Unavailable” indicates a stage never reached. Process maxima and VM pool observations are distinct. No measurement is a continuous high-water bound.

| Gemma, initial ownership unless stated | Before · B | GI candidate | After · retained |
| --- | ---: | ---: | ---: |
| Context / batch / microbatch | 4096 / 512 / 256 | 4096 / 512 / 128 | 4096 / 512 / 256 |
| K / V, attention MiB | Q8_0 / Q8_0, 119 | Q8_0 / Q8_0, 119 | Q8_0 / Q8_0, 119 |
| Recurrent / rotations MiB | none / 4.06 + 5.31 | none / 4.06 + 5.31 | none / 4.06 + 5.31 |
| Metal / CPU compute MiB | 284.51 / 28.52 | 142.26 / 14.26 | 284.51 / 28.52 |
| Constructor / release s | 2.726 / .101 | 1.176 / .071 | 2.726 / .101 |
| Peak RSS / footprint MiB | 4359 / 497 | 4372 / 481 | 4359 / 497 |
| Guard pool decline / min reserve margin MiB | 3254 / 8329 | 2924 / 7163 | 3254 / 8329 |
| Peak pressure / swap growth / pageout growth MiB | 1 / 0 / .156 | 1 / 0 / 0 | 1 / 0 / .156 |
| Acknowledgment prefill / decode tokens/s | 824 / 10.19 | 922 / 18.13 | 824 / 10.19 |
| Ack first draw / HTTP first delta s | .981 / 6.061 | .759 / 3.419 | .981 / 6.061 |
| Route / acknowledgment positions reused | 0 / 0 | 0 / 0 | 0 / 0 |
| Warm matched suffix reuse, separate screen | 796 | 796 | 796 |
| Restoration s | 3.176 | denied after .151 | 3.176 |

| Qwen, protected worker | Before · B | GI candidate | After · retained |
| --- | ---: | ---: | ---: |
| Context / batch / microbatch | 2048 / 512 / 256 | 2048 / 512 / 128 | 2048 / 512 / 256 |
| K / V, attention MiB | Q8_0 / Q8_0, 34 | Q8_0 / Q8_0, 34 | Q8_0 / Q8_0, 34 |
| Recurrent / rotation MiB | 50.25 / 2.12 | 50.25 / 2.12 | 50.25 / 2.12 |
| Metal / CPU compute MiB | 259.51 / 17.01 | 129.76 / 8.51 | 259.51 / 17.01 |
| Constructor / release s | 4.178 / .065 | 2.609 / .033 | 4.178 / .065 |
| Peak RSS / footprint MiB | 5003 / 415 | 3883 / 366 | 5003 / 415 |
| Guard pool decline / min reserve margin MiB | 6032 / 5520 | 5418 / 3010 | 6032 / 5520 |
| Peak pressure / swap growth / pageout growth MiB | 1 / 0 / .047 | 2 / 0 / .281 | 1 / 0 / .047 |
| Prefill / decode tokens/s | 243 / 18.14 | 304 / 20.20 partial | 243 / 18.14 |
| First draw s / prompt positions reused | 1.162 / 0 | .895 / 0 | 1.162 / 0 |
| Private / final positions | 1023 / 97 | 161 / 0 | 1023 / 97 |
| Time to observed public continuation s | 85.658 | unavailable | 85.658 |

CPU output buffers were about 1.00 MiB Gemma and .95 MiB Qwen. GI terminated during private generation. Its partial rates and lower process peaks cannot establish a faster or smaller completed journey. No inference about the speed of the retained configuration follows from different starting pool, compression, file cache, kernel warmth or observer overhead. The [B observer](step7s8b/README.md) also scheduled more draw-adjacent probes. C removed those extra asynchronous observations and retained the production guards.

### Lifecycle findings

- **QX succeeded as a context diagnostic.** Unforced delegation, exact request and task binding, persisted acknowledgment, verified release, lazy worker and validated Pine finding, then new Gemma admission +4,400 MiB over the floor. Restoration took 2.558 s. The first restored prompt evaluated all 1,307 positions with zero reused. One pin, commit and consumption. Continuation observed at +73.455 s, ordinary “Moss” afterward. Same-store cold reopen matched five messages, one receipt and continuation, zero pending. No remaining leases or holders. This is a single pass with original compute and an experimental larger worker.
- **GI stopped safely.** Gemma selected the same unforced automatic route, persisted two acknowledgment rows linked to the exact authorized task and released. Qwen entry pool was 9,964 MiB with +748 margin versus B's +3,872. QX had 11,797 and +1,557 under the higher scoped floor. There is no controlled basis for attributing the difference to compute settings.
- GI reasoning began with 1,024/256 and 72/120 s in force. At t=22.538 the worker monitor read pressure 2, 25% availability and pool 4,546 MiB. Even with 3,010 MiB above reserve, pressure independently required cancellation. Generation stopped about 41 ms after that recorded check. No final positions, finding, archive, pin, continuation, receipt or consumption. Measured stop latency is for this observation only.
- After the 33 ms worker close, the fresh Gemma entry check read pressure 2 and 4,583 MiB, about 2,585 below the 7,168 floor. Pressure rejected immediately. The capacity-only wait could not override it. Lifecycle entered restore_failed. At +0.536 s after close an observer saw pressure 1 and 9,668 MiB. This is evidence of lag, not permission to bypass the earlier denial. No later request, deferred recovery attempt, public synthesis or follow-up was performed. The original two messages reopened identically, revision 1, zero pending. Scheduler queues, thread, active lease, owners and both file holders cleared. The observer's terminal complete event records cleanup, **not successful qualification**.

**Decision.** No production adoption. The user-facing settings, precedence, preferences, automatic enable and disable behavior, qualified protocol, configuration and inference code are unchanged. No candidate-specific knobs. **Zero production savings retained and none spent on context.** The measured lower graph reservations remain diagnostic evidence. A single rejection under different host conditions is insufficient to condemn smaller microbatches. It does block adoption in this phase. No second attempt or unqualified partial rollout.

### Final policy and unresolved limits

Gemma and Qwen cold estimates 5,632 / 7,680 MiB, entry 7,168 / 9,216 and running reserve 1,536. The 512 MiB post-weight allowance remains inside each cold estimate. Unknown profiles still use the existing conservative size fallback. Same numeric fallback is not validation of a new tuple. No reduction of thresholds or safety checks. Concurrent eligibility remains exactly as in B, including lazy local ownership, incremental worker admission and context limits. Paired GPU contention and memory safety remain unqualified until 7S8F. A/B pressure history, this actual stop and sparse observations preclude any sustained-reliability or percentile claims. H01, T05 and J04 in the [issue register](STEP7S5_ISSUES.md) stay open, as do the other 7S5 and suspended 7S7 issues.

## Engineering verification

- Fresh unchanged tracked export, 203 targeted tests and 50 subtests passed including native argument and prefix boundaries, grammar and reserve, scope and invalidation, owner cancellation, admission, release, deferred restoration, scheduler and delegation controls, findings, persistence and G.3 recovery. Fresh collection confirmed 332 tracked and 1,070 maintained tests. All 17 frontend tests passed.
- Isolated rejected candidate had 99 focused passes and 47 subtests, including ten selector cases. These tests did not qualify its real lifecycle. [Thirteen offline diagnostic cases](step7s8c/test_evidence.py) verified measurements, effective placement, context capacity, matched prompt digests, resource checks, successful QX and rejected GI. Controller tests cover authority variants that were not each repeated with weights.
- [Reused 7S8A](step7s8a/regression.txt) full passes 332 + 215 subtests, 1,070 + 464 subtests, nine G.3 controls, 134 ordered B/D/F records, twenty durable byte references, native, vocabulary, character and routing controls. Confirmed unchanged app/tests/scripts in both exports before instrumentation. Rechecked saved comparisons and hashes. No regeneration of unrelated expectations. Full suites were not rerun for the unchanged shipping tree.

## Verdicts

| Area | Verdict | Evidence |
| --- | --- | --- |
| Backend capability inventory | PASS WITH LIMITATIONS | Effective native checks, no mixed proof or graph split counts |
| Gemma compute optimization | PASS WITH LIMITATIONS | Measured 142.25 MiB less Metal compute, no adoption |
| Qwen compute optimization | PASS WITH LIMITATIONS | 129.75 MiB less, finalist stopped under pressure |
| Gemma KV-cache optimization | PASS WITH LIMITATIONS | F16 and Q4_0 measured, Q8_0 retained |
| Qwen KV-cache optimization | PASS WITH LIMITATIONS | State unchanged at F16, lower precision deferred |
| Numerical fidelity | PASS WITH LIMITATIONS | Fixed suffix comparison only, no broad equivalence |
| Prefix-cache correctness | PASS | Matched suffix reuse, session isolation, restored owner and deterministic negative controls |
| Gemma context expansion | PASS WITH LIMITATIONS | Additional history and correct larger input, slower prefill |
| Qwen context expansion | PASS WITH LIMITATIONS | Larger fit and actual protected journey, larger source not generated |
| Longer reasoning feasibility | BLOCKED | Current private deadline excludes proposed budgets at measured rates |
| Memory improvement | PASS WITH LIMITATIONS | Graph reservations reduced experimentally, no deployed savings |
| Inference performance | PASS WITH LIMITATIONS | Matched measurements, noisy first-use and short generations |
| Resource safety | PASS WITH LIMITATIONS | Pressure enforced and cleanup confirmed, subsequent live recovery unknown |
| Protected sequential execution | ISSUES | QX passed, GI could not restore the foreground |
| Engineering regression | PASS | Fresh targeted checks and unchanged production references |
| Production readiness | BLOCKED | Proposed change failed integrated qualification |
| **Overall 7S8C** | **PASS WITH LIMITATIONS** | Investigation complete, existing production tuple retained |

## 7S8D plan only · Apple Neural Engine feasibility

Start with the exact original configuration and guard policy above. Use the current GGUF/Metal path as the comparison reference. No Core ML packages installed, weights converted, ANE workload run or heterogeneous execution started in C.

1. Inventory the installed OS and available tooling, model provenance and authorized source weights. Determine whether a supported conversion source and matching tokenizer, chat template, metadata and quantization semantics exist. Do not treat a GGUF as an already executable Core ML package. Stop at a documented compatibility gap before converting a model.
2. Map one representative Gemma local and global block including shared-KV reads, windowing, position handling and cache updates. Separately map Qwen attention and recurrent convolution/state updates. Inspect operator, dynamic shape, precision, stateful prefill/decode and reset support. Record unsupported operations and likely device transfers.
3. Only if separately authorized and feasible, bound a proof to representative blocks and a fixed short public input. Verify actual placement and fallback, reference logits, numerical drift, state updates, prefix invalidation and cancellation. Measure compile/load time, first draw, sustained decode cost and simultaneous working buffers against the C controls. Treat ANE and GPU allocations as potential consumers of the same unified pool. No extra memory assumption.
4. Require verified state correctness, a plausible whole-model resource budget and a measurable benefit before recommending any larger conversion. Leave partitioned inference to 7S8E, concurrent qualification to F and sustained reliability to H.

**Stop at 7S8C.**
