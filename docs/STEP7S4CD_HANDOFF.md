# Phase 7S4 production qualification

## 7S4F closure · December 7, 2026

**Overall verdict · PASS for protected sequential production on the Apple M3 Pro with 18 GiB of unified memory.** This closure combines the actual-model journeys from 7S4B/E and 7S4C/D with the current configuration audit and regression run. It supersedes the open native L3 gate in the 7S4A handoff. [L3 and migration](STEP7S4A_HANDOFF.md) · [Automatic delivery and compact status](STEP7S4BE_HANDOFF.md)

| Capability | Verdict | Evidence |
| --- | --- | --- |
| Production infrastructure | PASS | Native companion startup, Gemma chat, prefix reuse and shutdown. Real loopback tests also exercised a popup-owned server starting, streaming and draining on exit. Chromium exercised the popup assets. Cocoa/WKWebView window launch was outside this verification. |
| L3 continuity and persistence | PASS | The flat production store reopened after migration. Actual Gemma recalled an approved quote. Qwen received authorized L3 evidence through the detached worker. Reopen, cancellation, recoverable writes and profile/session isolation passed deterministic regressions. |
| Native sequential reasoning | PASS | The protected path released Gemma, ran real Qwen to a validated archive, released Qwen and restored Gemma. The starting routing signal was controlled. |
| Automatic finding delivery | PASS | A separate assistant continuation and its consumption marker committed together. Reopen preserved both without another delivery or another user turn. |
| Finding synthesis | PASS | Real Gemma attributed the original request, kept the 4/5 split, 9 confirmed kits, difference and shortfall of one, and minimum of 10. It applied the newer library and Saturday corrections and kept the last kit conditional. |
| Compact status interface | PASS | Chromium observed Preparing, Thinking, Writing, Waiting and Replying, followed by one assistant result. Drafts remained editable and a session switch hid the other session's finding. |
| Foreground availability | PASS within qualified conditions | Resident Gemma answered before and after the concurrent-policy capacity refusal. While Gemma is parked, a send requests worker reclaim and returns a retryable draft. Once Gemma restores, that draft can be sent. |
| Resource safety | PASS within qualified conditions | Live guards checked sequential load, generation and restore and denied an under-capacity paired load. Release, eviction, cancellation, and pressure handling also have deterministic coverage. |
| Independent native ownership | PASS | Separate role owners and contexts, exclusive handoff and teardown. Deterministic tests cover independent scheduling and lease boundaries. |
| Native simultaneous inference | Hardware qualification deferred | Admission refused Qwen before construction. Simultaneous native sampling and foreground latency during such sampling remain unmeasured. |
| Automatic routing quality | Deferred to 7S5A | Automatic delegation stays enabled. Actual Gemma has answered complex tasks directly. The controlled routing signal verifies infrastructure independently of that choice. |
| Regression suite | PASS | 927 Python tests and 299 subtests, 18 Node tests, Chromium popup smoke, and the website production build. The host-backed final runs required no suite exclusions. |

### Effective macOS startup

The normal entry point is `.venv/bin/python -m app popup`. It can reuse a ready compatible loopback backend or start its own. `python -m app server` and the macOS service script use the same settings and role preflight. Startup configuration is resolved from `AKANE_` environment variables, bare aliases, explicit local-secrets values, saved runtime preferences, and built-in defaults, in that order. The sample environment file is sourced explicitly when used. The audit found no relevant process environment overrides and no root `.env` or saved `app/runtime/runtime-settings.json`. Local configuration selects popup and its loopback URL and carries a shared-mode `MODEL_PATH`, while the independent role paths came from the defaults. This records the behavior of a new launch in the audited environment. [Startup and preferences](../app/core/config.py) · [Popup launch](../app/ui/popup.py)

| Setting | L1 · Gemma 4 E4B QAT UD-Q4_K_XL | L2 · Qwen3.5-9B Q4_K_M |
| --- | --- | --- |
| GGUF size | 4,215,695,776 bytes | 5,680,522,464 bytes |
| Context | 4,096 | 2,048 |
| Private thinking | Off | On for the qualified pair |
| Private reasoning budget | Disabled | 1,024 positions, including the application-inserted close when needed |
| Private reasoning deadline | N/A | 72 s |
| Final output cap | 256 for ordinary replies and finding synthesis, 64 for an isolated acknowledgment | 256 |
| Model execution deadline | No dedicated model deadline. The popup bridge has a separate 600 s HTTP socket timeout and the native resource guards have their own deadlines. | 120 s after the lazy native borrow, with separate queue and load boundaries |

The GGUF header check verified `gemma4` and `qwen35`. Darwin arm64 27.2.1 reported llama-cpp-python 0.3.36 with GPU offload available. The native runs used llama.cpp/Metal, mmap, Q8_0 K/V cache, flash attention, batch 512 and microbatch 256. The 4,096-context, 2,048-private, 1,024-final, 480-second Qwen configuration was a proposal. The selected local role paths, contexts, lazy mode and enabled thinking select the qualified runtime limits above. The settings validator caps that execution override at 120 seconds. [L1 native setup and cap](../app/ai/conversation/native.py) · [L1 interaction budgets](../app/ai/conversation/interaction.py) · [L2 private and final budgets](../app/ai/background/native.py)

Automatic and asynchronous delegation, lazy Qwen loading, a 60-second idle unload interval for a retained worker, and guarded concurrent scheduling are enabled by default. On this hardware, set `AKANE_NEXT_L2_CONCURRENT=false` in the backend process environment or save the equivalent runtime preference and restart the backend. Explicit sequential mode closes Qwen when the native handoff ends and restores Gemma. Under the default concurrent policy, insufficient paired headroom refuses Qwen and keeps Gemma resident. The audit verified both configuration resolutions without altering local preferences. L3 owns continuity and approved evidence in `app/memory/` using validated JSON. Runtime preferences live under `app/runtime/`. Foreground turns keep resource priority.

### Native and memory evidence

| Observation | Retained measurement |
| --- | --- |
| Gemma chat and prefix reuse, before / after guarded Qwen refusal | First visible text 2.523 / 1.453 s, completion 2.769 / 1.697 s. The second turn reused 668 tokens. The input lengths differed. |
| 7S4B/E Qwen | 322 prompt tokens, 1,046 sampled tokens, 22 final tokens, normal completion in about 53.4 s. Actual Gemma followed with one automatic continuation. |
| 7S4C/D Qwen | 349 prompt tokens, 1,023 sampled private tokens, 94 final tokens, normal completion in 60.94 s. Cold Qwen load took 3.93 s and Gemma restore took 2.89 s. |
| 7S4C/D Gemma synthesis | Corrected worktree stream took 5.868 s at 1,947 input tokens. Exported C/D checkpoint replay took 6.249 s at 1,976. Both committed the continuation at exchange revision 2 and transcript version 3. |
| Concurrent-policy refusal | 8,760,295,424 bytes available vs. 9,663,676,416 required for Qwen. Shortfall 903,380,992 bytes, about 0.84 GiB. Qwen was never constructed. No GGUF holders remained at close. |
| Protected sequential load | Green preflight at 14,087,077,888 bytes. Qwen cold-entry reading 13,815,480,320 bytes, last constructor boundary 7,747,125,248. Generation readings ranged from 7,459,258,368 to 8,128,299,008 bytes. Gemma restore admitted at 14,021,836,800 bytes. |

The admission policy retains estimated cold allocations of 5.5 GiB for Gemma and 7.5 GiB for Qwen plus a shared 1.5 GiB running reserve, totaling 14.5 GiB. Prior distinct-buffer and mapped-weight estimates of 4.319 and 5.629 GiB describe different measurements from peak concurrent use. The 233 ms median main-thread counter reading in C/D is a measured overhead to carry forward. Phase 7S8 has a provisional 12–13 GiB combined admission target subject to measured native calibration. Revisit simultaneous inference in 7S8 or after a hardware upgrade with adequate measured headroom. Keep the intended model pair. No further native run was needed in 7S4F. The retained 7S4B/E and 7S4C/D native evidence is in their documented local temporary directories.

### Regression closure and checkpoint

- The snapshot test now checks the version field. The local-slot integration tests separate completion, explicit cancellation, timeout, admission failure, and foreground preemption over streaming and JSON. They assert the rejected draft stays out of history, can be resent after restore, and that successful delivery adds just one durable assistant continuation.
- Historical prompt checks now match the current instruction structure, sidecar rules and removal of fictional voice examples. Manual-selection tests that still verify the compatibility API isolate it from automatic delivery. The compact polling regressions verify stale-state rejection, healthy continued polling and terminal status. The Chromium smoke follows the production automatic delivery flow while retaining its memory, settings, commit and cancellation checks.
- The historical model qualification probe had intercepted the resource guard with an outdated keyword signature. It now forwards the guard options. Production runtime source, budgets, sampling and storage were untouched by 7S4F. The old manual-delivery and fictional-voice experiments remain historical. The release evidence uses the current companion path.
- The first sandbox baseline failed on ephemeral loopback and pressure-reader restrictions. The host-backed diagnostic baseline had 27 failing cases after isolating the removed fictional-example import. The complete host-backed final Python run passed with zero skips or exclusions. The website build used existing dependencies and Node 22.12.0. The Chromium fixture used the existing Playwright/Chromium installation. Tests ran against isolated fixture data. The existing user store and saved preferences were left intact.
- The checkpoint contains `app/tests/test_next_production.py`, `scripts/validate_step7b4_popup.cjs`, `scripts/gguf_fixture.py`, and this handoff. The three executable files total **+446/−26** relative to the starting Git commit. The helper and DOM script were already local files. The broader local test repairs stay with their existing fixtures and support scripts. They are `tests/test_{async_delegation,character,conversation_style_evaluation,decision_calibration,gemma_native,instruction_consolidation,instruction_ownership,l2_reserve_evaluation,model_configuration_evaluation,prompt_diagnostics,remote_l2}.py`, `tests/test_background_tasks.cjs`, and `scripts/model_configuration_trials.py`. The local README, environment example and historical roadmap now point to the qualified operating mode and current roadmap. The checkpoint excludes private state, preferences, models, native logs, and unrelated pre-existing work.
- The clean export passed 46 application Python tests, two Node tests and the Chromium smoke. Two historical tests were excluded only in the clean export because they use a local V2 audit script and a local Phase 6C storage fixture. Both passed in the full worktree run.

### Roadmap and exact continuation point

**Next is 7S5A · Automatic delegation and routing accuracy.** Start from the qualified protected sequential baseline with automatic delegation enabled. Freeze and measure first-pass native Gemma choices for matched direct, new L2-worthy, ambiguous and existing-work requests. Compare them with the controlled infrastructure path and record correct calls, misses and unnecessary delegation before any prompt or policy change. Reasoning budget experiments belong to 7S5C. This phase ends at 7S4F.

| Phase | Ordered work |
| --- | --- |
| 7S5 · Integrated intelligence | A routing accuracy. B relevant L1/L2 contextual retrieval. C reasoning accuracy, budgets and constraints. D persistent analytical memory and semantic finding retrieval. E Gemma evaluation of Qwen findings. F cross-session contextual intelligence. G integrated evaluation. |
| 7S6 · Codebase simplification | Delete obsolete compatibility paths where qualified behavior allows it, consolidate ownership and orchestration, and reorganize by feature. |
| 7S7 · Natural conversation | Refine character, questioning, spontaneity, humor, opinions, emotional awareness, memory usage and synthesis. Evaluate through human conversations. |
| 7S8 · Memory and heterogeneous inference | A native memory/performance baseline. B admission calibration. C KV-cache and compute buffers. D llama.cpp ANE feasibility. E heterogeneous Gemma/Qwen execution. F GPU/ANE concurrence. G embedding acceleration. H final memory, latency and concurrency qualification. Investigate conservative margins, temporary buffers, batch/microbatch sizing, cold peaks and adaptive residency. Target operation alongside ordinary desktop apps, including Chrome and Discord. |
| 8 · Real-time interaction | A streaming local STT/TTS. B interruptible full-duplex conversation. C expressive voice and avatar. |
| 7C · Authorized agentic tool execution | A registry and contracts. B L1 delegation and L2 tool selection. C iterative tools and reasoning. D workspace permissions and execution safety. E read-only code awareness through file reading, repository exploration, symbol search, Git inspection, architecture and debugging. F tool-result synthesis and L3 integration. G integrated qualification. |
| 9 · Perception and autonomy | A visual perception. B gaming intelligence. C proactive behavior. D integrated autonomous companion. |

## 7S4C/D evidence record · Native overlap and finding synthesis

Qualification date 2026-12-07. The starting commit was `430526b1` with existing local prompt and website changes. Native probes used the current application worktree, its llama.cpp Metal backend and isolated stores. Only the initial delegation action was controlled. Natural routing quality remains deferred to 7S5A.

## Effective settings and ownership

- Apple M3 Pro with 18 GiB of unified memory, macOS 27.2.1, and llama-cpp-python 0.3.36. Gemma 4 E4B QAT UD-Q4_K_XL (4,215,695,776 bytes) uses 4,096 context positions with thinking off. Qwen3.5-9B Q4_K_M (5,680,522,464 bytes) uses 2,048 context positions, thinking on, a 1,024-token private budget, a 72-second private-phase limit, a 256-token answer budget and a 120-second execution limit. Native mmap, Metal offload, Q8_0 KV, flash attention, batch 512 and microbatch 256 were retained.
- Local concurrent mode, automatic asynchronous delegation and lazy Qwen loading are the production defaults. Each role has an exclusive native binding and context. The schedulers allow an independently owned Gemma turn during a running Qwen job. The cold-constructor lease gates turns until the constructor unwinds. Load, model use and close stay within the corresponding ownership boundaries. Native prefix reuse compares token IDs and positions within the same scope and layout. Cancellation, context replacement and mismatches invalidate reuse.
- The foreground guard admits resident Gemma at green or yellow pressure with adequate headroom and bounded paging. A foreground reclaim request cooperatively stops active Qwen work or releases idle Qwen through its scheduler lease. Optional maintenance yields to ordinary turns. In concurrent mode a Qwen capacity refusal leaves Gemma resident. Explicit sequential mode (`AKANE_NEXT_L2_CONCURRENT=false`) parks Gemma before Qwen, releases Qwen after use, then restores Gemma. That path uses the same owners, policy and model files.
- The foreground entry reading is synchronous and invokes `memory_pressure -Q`, `sysctl` and `vm_stat` in series. The baseline probe's four main-thread runtime readings took a median 233 ms each, including telemetry overhead. Continued monitoring runs off-thread. A Qwen cold start can also have a general work monitor and a constructor monitor sampling the same host counters. The constructor additionally checks allocation boundaries, and the wider guard covers inference and cancellation. These checks add work but there was no evidence that scheduler serialization or counter collection caused the measured capacity refusal. No guard consolidation was made.

## Calibration and timings

| Effective estimate or threshold | Before | After |
| --- | ---: | ---: |
| Gemma cold allocation | 5,905,580,032 B | 5,905,580,032 B |
| Qwen cold allocation | 8,053,063,680 B | 8,053,063,680 B |
| Shared running reserve | 1,610,612,736 B | 1,610,612,736 B |
| Remaining post-weights allowance within the cold estimate | 536,870,912 B | 536,870,912 B |
| Gemma cold entry pool | 7,516,192,768 B | 7,516,192,768 B |
| Qwen cold entry pool | 9,663,676,416 B | 9,663,676,416 B |

The actual concurrent-mode run began at green pressure with a 13,105,610,752-byte pool. At idle Gemma residency the pool was 8,670,445,568 bytes, 4,435,165,184 bytes below the initial reading, and the probe process's physical footprint increased from 27,738,592 to 343,560,296 bytes. With Gemma still resident after acknowledging a controlled task, Qwen admission observed **8,760,295,424 bytes**, **903,380,992 bytes (0.84 GiB)** below its 9,663,676,416-byte requirement. Admission failed before Qwen construction, with no Qwen sampling timestamps. A later host reading also fell below the initial headroom that would have justified retrying the dual load.

Gemma answered the same memory question before dispatch and after Qwen's refusal using the same binding and context. First visible reply text and completion were 2.523 s and 2.769 s before dispatch, and 1.453 s and 1.697 s after refusal. First native samples were at 2.446 s and 1.377 s. The prompts differed in length and the second reply reused 668 tokens. These timings establish foreground availability without Qwen. Latency while Qwen was sampling remains unmeasured. The host stayed green. Existing swap was 1,417.44 MiB throughout, with host pageouts increasing 0.03125 MiB from the initial reading. Immediately after close, both GGUF files had no remaining holders. The measured pool was 8,771,239,936 bytes and the probe footprint had fallen to 216,122,400 bytes. File-backed pages and other host activity affect the VM pool after owner release.

Earlier exact-artifact calibration measured mapped weights plus distinct buffers of 4.319 GiB for Gemma and 5.629 GiB for Qwen. Allocator output included about 402 MiB for Gemma KV, output and compute and 346 MiB for Qwen, including recurrent state. Separate host-pool observations for standalone Qwen declined by 6.07 GiB and by 7.529 GiB in an interrupted run. Mapped bytes, distinct allocations, RSS, Mach physical footprint, compression and the host admission pool describe different quantities and cannot be added. The current refusal establishes a shortage against the enforced cold-load estimate while Gemma is resident. It leaves the actual peak under overlap and the amount of conservative margin unresolved. [Prior calibration and allocator evidence](UNIFIED_NATIVE_MEMORY_POLICY_HANDOFF.md)

The sequential calibration started green with a 14,087,077,888-byte pool. Gemma release preceded Qwen's first cold guard sample by about 0.26 s. Qwen cold load took 3.93 s, from a first entry reading of 13,815,480,320 B (about 13.0 GiB) to 7,747,125,248 B (about 7.2 GiB) at the final checked constructor boundary. Its early private reasoning reading was 7,677,280,256 B with 4,271,652,864 B process RSS and 387,224,832 B Mach physical footprint. During Qwen's generation the pool ranged from 7,459,258,368 to 8,128,299,008 B. Pressure stayed green, swap was flat or fell, and pageout growth was 0.03125 MiB after generation began. At the sampled empty, Gemma-resident and early Qwen phases, total host compressor occupancy was 1.51, 1.82 and 1.96 GiB respectively. Total wired memory was 2.58, 6.69 and 8.09 GiB. These are host counters.

Qwen sampled 1,023 private tokens, closed thinking at the configured application budget, and finished the 94-token finding normally in 60.94 s. The sampler log contains monotonic timestamps and role/phase labels without storing private tokens. Qwen release was followed by a Gemma restore admission reading of 14,021,836,800 B. Gemma's guarded restoration took 2.89 s. Dual residence, overlapping native samples and foreground latency under active Qwen are outstanding. Earlier historical overlap used a different implementation and does not qualify this checkpoint.

## Synthesis

The actual Qwen result concluded that 4 blue and 5 red kits gave 9 confirmed, with 1 more red than blue and a 1-kit shortfall against a minimum of 10. It described the extra blue kit as unconfirmed and used the original Friday delivery estimate. A newer real user turn corrected the workshop to the library and the tentative delivery day to Saturday, and asked for a brief acknowledgment. The original automatic delivery acknowledged that correction a second time without giving the finding. Strengthening the system instruction alone produced the same failure because the native envelope still described the correction as a current request.

Only automatic Gemma finding delivery now uses a finding-specific instruction in the final native frame. It identifies the latest user statement as a quote for factual corrections and directs Gemma to answer the earlier task using attributed evidence. The prompt keeps the actual user wording and the original request's source binding. The model generates the answer in one pass and the existing claim and commit path records it.

A native Gemma replay with the exact archived Qwen finding and saved correction preserved the 4/5 split, 9 confirmed kits, the difference and shortfall of one each, and the 10-kit minimum. It made reaching 10 conditional on one additional blue kit arriving Saturday and applied the library correction. It preserved the two real user messages, appended one assistant continuation, advanced the transcript version from 2 to 3 at exchange revision 2, recorded the delivery by task ID and left no replayable finding. Qwen had already released its context, and only the isolated evaluation profile was reopened. The initial Qwen trial itself completed and archived the finding, but its probe had assumed the production flat filename in a custom store, which uses profile-scoped UUID filenames. Reopening the archived fixture recovered the result without recomputing Qwen.

## Gate verdicts

| Gate | Result | Evidence and limits |
| --- | --- | --- |
| Native concurrent inference | **BLOCKED** | Admission refused Qwen before construction, so there were zero overlapping samples. Independent ownership and scheduling passed deterministic checks. |
| Foreground responsiveness | **ISSUES** | Native Gemma remained responsive through the capacity refusal and reused 668 prompt tokens. Latency while Qwen is actively sampling remains unqualified. |
| Resource safety | **PASS** | The live guard refused a below-threshold cold load, retained Gemma and later released both files. The sequential run exercised both cold-load and running checks. Yellow/critical pressure, cooperative preemption and shutdown races were covered by deterministic tests and prior 7S4A evidence. Live safety during overlap remains unqualified. |
| Sequential fallback | **PASS** | The explicitly selected protected path closed Gemma, ran native Qwen to a saved finding, closed Qwen and restored Gemma. |
| Finding synthesis | **PASS** | Native Gemma incorporated the newer correction into one answer while preserving the original task, numbers, constraints and uncertainty. |
| Automatic finding delivery | **PASS** | Native assistant-only commit and ledger verification plus the focused restart, preemption, cross-session and atomic-write regressions. |

## Verification and continuation

- Final focused worktree regression run passed 168 Python tests and 55 subtests. It covered independent native leases, capacity refusal, native prefix reuse, yellow and critical readings, foreground reclaim, cancellation and shutdown, L3 persistence and finding lifecycle. All three Node status tests passed.
- A wider run had 197 passing tests and four failures in `test_next_production.py`. The same four failed on an unmodified export of `430526b1`. One expects the legacy snapshot shape without `version`. The three local-slot variants expect a different sequential foreground-preemption outcome. These baseline failures remain open.
- The isolated checkpoint passed all 13 focused delivery and L3 tests and the native Gemma replay of the real Qwen finding. The checkpoint includes `gemma.py` (14 additions, 6 deletions), `interaction.py` (2 additions), the delivery regression (4 additions, 1 deletion), and this handoff. Existing local character, conversation and website edits are outside the checkpoint. No safety limit, model configuration, storage implementation or UI status indicator changed.
- Local evidence is under `/private/tmp/akane-7s4cd-native/`. The concurrent root contains the baseline and guarded refusal trace. `synthesis-complete/` contains real Qwen generation timestamps and the archive. `delivery/` contains the failed synthesis, `delivery-envelope/` the corrected worktree synthesis, and `checkpoint-delivery/` the corresponding clean-checkpoint probe. These isolated stores and logs are outside version control.
- The follow-up is recorded in the [7S4F closure](#7s4f-closure--december-7-2026). A future overlap gate requires a fresh green-pressure run with enough measured VM pool after Gemma is resident to admit Qwen, interleaved private Qwen and foreground Gemma sample timestamps, foreground completion ahead of Qwen, and owner/guard evidence.
