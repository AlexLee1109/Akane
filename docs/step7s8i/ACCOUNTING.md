# 7S8I measurements and decisions

The test host was an 18 GiB Apple M3 Pro. These are short, seeded observations on the local 7S7Q and H-B overlay. [Offline results](results.json) come from [reduce.py](reduce.py). No endurance qualification or admission change.

## Matched foreground replay

[Before](Before.jsonl) uses the local starting tree and installed 0.3.38 library. [Default](Default.jsonl) adds faster admission reads and bounded KV reuse with that same library. [Optional](After.jsonl) also selects the release library. Each fresh process runs the same two-turn watercolor exchange in five independent sessions in the same order with seed 42 and the production sampling profiles. All ten input token hashes and all ten replies agree across all three cases. Repetition stabilizes the comparison on these prompts. It does not measure the diversity of real conversations. The default replay preceded the final library identity check. [WorkerStock](WorkerStock.jsonl) also exercised the installed library with the final check.

| Median unless a single observation | Before | Default | Optional |
|---|---:|---:|---:|
| First request after startup, ms, n=1 | 1,238 | 1,003 | 940 |
| Session switch first delta, ms, n=4 | 1,199 | 204 | 166 |
| Session switch completion, ms | 1,693 | 628 | 601 |
| Same-session follow-up first delta, ms, n=5 | 338 | 207 | 165 |
| Follow-up completion, ms | 1,198 | 919 | 921 |
| Follow-up native decode metric, draws/s | 32.90 | 36.96 | 36.19 |
| Follow-up entry counter queries, ms | 140.79 | 8.22 | 8.85 |
| Prompt assembly including tokenization, ms | 4.68 | 4.76 | 5.20 |
| Tokenization before native entry, ms | 4.14 | 4.24 | 4.53 |
| KV check and trim, ms | 0.14 | 0.14 | 0.16 |
| 53-position prefill call, ms | 5.99 | 6.29 | 6.43 |
| Wait after prefill, ms | 83.67 | 83.47 | 82.87 |
| Two private sampler calls, ms | 40.76 | 45.16 | 2.58 |
| Single evaluation / wait, ms | 1.93 / 23.27 | 1.60 / 23.18 | 2.57 / 22.84 |
| Process peak sampled RSS, MiB | 2,956 | 2,957 | 2,930 |
| Process peak sampled footprint, MiB | 469 | 470 | 442 |

The send clock starts before reservation and ends at the first public delta. Startup was separately 1.89 / 1.40 / 1.37 s, including constructors of 0.90 / 0.65 / 0.64 s. These single loads had uncontrolled file cache state. Cold means a fresh owner. No cold-start trend or guaranteed Gemma footprint reduction follows. Matched probes insert a synchronization after each binding eval to separate outstanding work from sampling. Production and the integrated exercise use normal synchronization. Times are nested, individually aggregated and cannot be summed. Tokenization can include other vocabulary work since the last generation, especially at startup. Decode follows GenerationMetrics from the first sampled ID through exit, including routing and host stalls. It is not pure Metal throughput.

Three bounded memory commands were costing about 40 ms each under Gemma versus about 2 ms empty. CPython 3.13 on this host requires close_fds=False to take the posix_spawn path for these absolute executables. Only memory_pressure, sysctl and vm_stat use this change. Explicitly inheritable descriptors can pass to those three trusted system utilities. Python-created descriptors default to non-inheritable. No counter cache, skipped checks, shell or threshold changes. This also avoids repeated fork stalls during decode.

Warm reuse stayed at 789/842. A different session under the same profile now retains exactly the verified 753-token frame, leaving 52/805 positions. Even identical dialogue gets trimmed. The live owner, incoming IDs, binding IDs, scope and before/after sequence positions must agree. A changed profile, changed creation time for the same ID, unverified frame, failed trim, abandoned stream or discarded donor falls back to reset. Finding attachments still cannot donate. The private decision is removed before public sampling. The immutable frame stays causal, with a fresh sampler and fresh suffix logits.

## Native path

The source references below are relative to the pinned vendor tree in [the restart guide](../STEP7S8I_RESTART.md). The [instrumentation patch](experiment.patch) is separate from the [release patch](../../native/7s8i/efficiency.patch).

- In src/llama-context.cpp, scheduler reservation plans prefill and decode. process_ubatch reuses only a compatible active graph. The first single-token call after a different prefill shape rebuilds. Subsequent matching calls, including the public rewind, normally reuse it. The warm 30-draw replay saw 28 graph hits in each build. A fresh sampler does not imply a fresh graph.
- [Trace](graph.log) I_GRAPH columns give tokens, reset plus build, scheduler allocation, input setup, compute submission in microseconds, then node count. The warm 53-token prefill took 611 / 2,800 / 1,247 / 2,286 µs. Stock single-token rebuild medians were 456 µs for build and 2,714 µs for allocation. Reused input setup took 11 µs. Long cold microbatch allocation or submission intervals can include GPU waits. ggml/src/ggml-backend.cpp synchronizes on backend transitions, copies and re-reservation. These wall times cannot isolate allocator CPU cost or device kernel time.
- ggml-alloc.c reuses arena space according to graph lifetimes. The Metal compute arena stayed at 102.09 MiB, CPU 24.53. The output buffer holds one 1 MiB row. The embedded Metal backend reported fusion and flash attention enabled, shared buffers, residency sets and 43/43 layers offloaded. ggml-metal-fusion.cpp includes shape-dependent RMS norm, multiply/add and matmul/add patterns. No per-pattern execution counts claimed. Changing fusion diagnostics can serialize encoding.
- src/models/gemma4.cpp builds the CPU per-layer row gather first, prefetches indexed rows and projects the per-layer inputs. Local and full attention share appropriate earlier KV sources. Before KV-sharing layers it gathers only requested rows and packs their masks. One final projection uses tied token weights and logit softcapping. The output is dense over the vocabulary. Lazy access to Gemma's ordinary table would not remove that read. Full-window storage, 34 + 85 MiB Q8 KV and the lazy 1,512 MiB table remain intact.
- [One-row experiment](Graph.jsonl) alternated the stock and bypass paths in order 01101001 across eight identical fresh prompts. Removing redundant single-row gathers and mask packing cut 2,282 nodes to 2,259. Median per-run typical single evaluation including wait and sampling was 25.62 vs 25.71 ms and native decode 31.24 vs 29.93 draws/s. Same text and 16 graph hits per trial. **Rejected.** No scheduler rewrite, graph cache, kernel change or new compute reservation. Remaining single-token time is dominated by waiting for native work.
- The adopted native optimization is in src/llama-grammar.cpp. When every active stack starts with a positive token rule and there are at most two stacks, reject impossible IDs before allocating and decoding vocabulary pieces. Keep the native matcher, ordinary checks for surviving IDs, empty-stack and mixed-rule paths, and all sampling and acceptance logic. [Stock](masks-stock.json) and [release](masks-efficient.json) masks were byte-identical for all 262,144 candidates at the initial decision, after reply and delegate, and in range and mixed-rule controls. No change to prompts or number of passes.

## Qwen residency

The verified GGUF has distinct output.weight (Q6_K, 834,355,200 bytes at 10,968,288) and token_embd.weight (Q4_K, 572,129,280 bytes at 845,339,872). Both are 4,096 × 248,320. The 545.625 MiB CPU input table supplies indexed rows. Metal still needs the full output projection. src/models/qwen35.cpp previously left ordinary input unmarked. Merely switching lazy_mode on would have done nothing.

The release marks only untied input as eligible. The adapter requests ON for this file and pinned build with qualified last-row output. The existing src/llama-model-loader.cpp and llama-mmap.cpp exclude its range from eager advice and use random access. Unlike Gemma PLE, ordinary Qwen rows fault on access without a PLE prefetch hook. Metal wraps the remaining ranges. No duplicate model, embedding copy, recurrent rewind or removal of needed state. Qwen retains 34 MiB attention, 50.25 MiB recurrent state, 57.42 / 17.01 MiB Metal / CPU compute and 0.95 MiB output. The binding's unwritten scores capacity is virtual. No rejected cache, microbatch or output-limit experiment was rerun.

| Isolated 218-draw reasoning fixture | Diagnostic stock | Diagnostic lazy | Release stock | Release lazy |
|---|---:|---:|---:|---:|
| Repetitions | 1 | 1 | 2 | 2 |
| Input pages before | 101 | 0 | 34,074 | 34,068 |
| Input pages at open | 34,921 | 2 | 34,921 | 34,068 |
| Input pages at end | 34,325 | 101 | 34,921 | 34,074 |
| End-of-generation RSS, MiB | 5,739 | 5,142 | 5,749 | 5,216 |
| End-of-generation footprint, MiB | 380.5 | 378.1 | 378.2 | 376.1 |
| Constructor / close, s | 1.054 / .064 | 2.462 / .056 | .698 / .062 | .650 / .059 |
| Native draws/s | 15.32 | 15.11 | 16.63 | 16.70 |

[Diagnostic lazy](Qlazy.jsonl) ran first with a cold table, then [stock](Qstock.jsonl) started with those 101 pages. The latter brought in all 34,921 pages by open. The difference after generation was **534.75 MiB of system file cache**. Other weights were much warmer for stock. The [release lazy](WorkerFast.jsonl) and [installed](WorkerStock.jsonl) controls started with nearly full caches. Only 13.23 MiB separated final cached input pages despite a 533 MiB RSS difference. No eviction was forced. Lazy access can avoid populating cold pages but cannot reclaim a warm file cache on demand. Process footprint differed by about 2 MiB. No guaranteed physical reduction, lower admission budget, load acceleration or Qwen throughput increase is claimed. Sample sequences matched on four deployable runs, each with 217 graph hits and a correct seven-pack finding.

[Page counts](pages.c) use separate read-only mincore sampling at 16 KiB per page. Fields are page size, total pages, present pages, table span and present table pages. They describe system-wide physical file presence at that instant. RSS includes mappings, Darwin TASK_VM_INFO footprint can exclude clean mappings, and host counters reflect other processes. Never add these measures. Construction samples include model, driver, transient conversion and Python state together. No private byte attribution to each component.

## Bounded integrated exercise

[Mixed](Mixed.jsonl) ran for 79.93 seconds in a disposable profile using the optional build and experimental independent schedulers. No default changed. The foreground turn sent during cold Qwen loading returned its first delta in 163 ms while the constructor was still running. One load took 1.815 s guarded, including 1.684 s native, with many weight pages already present. H-B's 5.83 s observation and this one are unmatched.

While Qwen reasoned, four different sessions received identical 805-position prompts. For the outer two trials the observer discarded the donor to reproduce zero reuse. For the inner two it left production reuse intact. First text was 1,188 / 282 / 297 / 1,233 ms and total time 2.23 / 1.25 / 1.36 / 2.29 s. The two-condition medians of 1,211 and 289 ms isolate reuse on the final build. All four public replies agreed. Qwen advanced 23 / 19 / 20 / 23 private draws over the respective requests. It sampled a reasoning boundary after 832 private tokens and finished in 45.46 s. Only the finding reached the originating conversation once, correctly saving $5 on $40 vs $45. No new priority scheduling or worker throttling. Shared GPU work still limits concurrent decode. Draw intervals cannot demonstrate simultaneous Metal kernels.

The first resident-idle turn after a non-donating finding took 937 ms with no reuse. Its follow-up took 164 ms. During the accelerated maintenance window a 1,500-position foreground turn reused 753, reached first text in 1,016 ms and finished in 2.32 s. The same Qwen owner summarized four exchanges in 14.97 s. The original 20 messages remained intact. Kokoro produced one 24 kHz PCM chunk 6.15 s after send, with ordered presentation matching public text. The speech stream ran during compaction and finished after publication work. No playback or audio-input claim.

After publication a 1,214-position prompt retained 754 exact positions and reached first text in 639 ms. The changed history prevents longer safe reuse. **Semantic limitation** — the answer failed to recall Aunt Mina. The [original code and stock library control](Recall.jsonl) replayed the same synthetic sources and inserted the same intervening exchange. Both 824-position summary input hashes and 1,214-position post-publication hashes matched. The original paraphrase preserved the prop and corrected rehearsal day but omitted its giver. Gemma returned the identical miss. No corrective prompt, memory or generation pass was added.

The run sampled 7,617 MiB peak RSS and 1,299 MiB peak Darwin footprint including speech, pressure 1, zero swap growth and 0.69 MiB host pageout growth. Qwen input pages went from 622 to 869 after delivery and 613 after compaction. Final Gemma PLE presence was 1,057 pages. No inference owner or scheduler remained active. H-B's 7,903 peak / 7,269 warm RSS, 2,505 / 5,192 mapped MiB, and 350 / 1,850 ms observations are reference points only. Full 5,417 MiB weight coverage, 8,192 MiB cold pool, reserves, pressure, paging and holder checks remain in effect. No sustained concurrency qualification.
