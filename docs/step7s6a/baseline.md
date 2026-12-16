# Comparison baseline · 863dfbcb

Count the tracked app tree alone. UTF-8 splitlines including final unterminated line, comments, docstrings and blanks. Nonblank if strip is nonempty. Six package initializers included (9 physical lines). No generated files, examples or icon. Files are relative to root. The 69 tracked app paths include a 1,365,183-byte icon and a secret example outside source. Other repository classes and installed dependencies are in [development](verification.md) and [settings](application.md).

| Source | Files | Physical | Nonblank |
| --- | ---: | ---: | ---: |
| Python | 59 | 14,963 | 13,475 |
| JS | 4 | 2,960 | 2,660 |
| HTML | 1 | 132 | 128 |
| CSS | 1 | 900 | 782 |
| Prompt Markdown | 2 | 22 | 14 |
| Total | 67 | 18,977 | 17,059 |

The nine dirty paths alone add net 362 lines. Including the separate 57-line reset module and 597 ignored CSS/JS lines would give 73 files / 19,993 lines by direct workspace recount, outside qualification. Do not count generated website bundles or the model inventory.

**Method for H.** Use git archive of each selected SHA. [Inventory](inventory.tsv) joins path and count to module-level bindings, top-level classes, module functions and immediate class methods (including properties, excluding nested callbacks), external imports, in/out edges and direct test and script imports. @ suffix is definition line. JS symbol scan covers named functions, classes, method patterns and top-level const, not every anonymous event closure. [Imports](imports.tsv) has one row per Python binding, scope by indentation. Resolve import-from against package, include local imports and annotation edge. Count unique ordered file pairs, no implicit package-parent edges. Add the 12 prompt/static resource and JS consumer edges described in execution. Compare mutual reachability components of size >1. No inference that a missing edge proves no runtime use.

| Measure | Value and interpretation |
| --- | --- |
| Python declarations | 143 top-level classes, 204 module functions +448 methods. 352 non-underscore callables on module or nonprivate class by naming convention, not all supported APIs. HTTP 26 registered routes including static catchall. |
| Dependencies | 966 import bindings including stdlib and future, 238 distinct internal Python pairs, 250 with resources, 2 nontrivial components. Largest fan-in contracts 25, cancellation 21, provenance 17, json_store 14. host and adapter each use 21 modules. |
| Contracts | 88 top-level classes with annotated fields including private state. One repeated ordered field-name shape (ReplyStarted/ReplyCancelled), different kind literals. Zero proven interchangeable full contracts. |
| Wrappers | [53 sole-call bodies](calls.tsv) after stripping constant expression statements. Includes conversions, guard calculations and callbacks. One pure settings forwarder explicitly identified below. No automatic removal based on count. |
| Configuration / packages | 26 ordinary keys +4 prefixed-only. 2 base dependencies, 2 runtime extras with one package each, one test and one build requirement. |
| Major state | Eight coordination sites counted by responsibility: application session/replay, host decisions/commit, per-owner scheduler, residency/parking, native binding, profile transactions, automatic maintenance, frontend interaction. Multiple instances and caches detailed in [state](state.tsv). |
| Concentration | app.js 2419, host 1372, next_adapter 1305, popup 961, styles 900, scheduler 798, memory 671, conversation/native 658, interaction 587, json_store 569, task_findings 544, conversation/context 534. First split transport, rendering, persistence and lifecycle work out of policy owners. Keep scheduling transitions together. |

## Memory, no new weighted calls

Use [G.6 resource rows](../STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) on the unchanged production tree, M3 Pro 18 GiB. ps RSS KiB. A preload 138,960, Gemma 4,324,224, idle after ordinary conversation 4,443,152. Supplemental C preload 137,760, Gemma 4,439,760, Qwen 5,031,152, idle after delivery 3,693,456, after close 260,208. These are sequential observations. Primary C Qwen 5,708,720 and minimum available VM pool 4.792 decimal GB, pressure 2. Cold first-idle without chat not separately isolated. No new justification to load weights. File lengths 4,215,695,776 and 5,680,522,464 bytes. Policy estimates are guard inputs. RSS can include mapped pages. Physical footprint, native allocations, Metal buffers, actual free physical RAM and total unified usage cannot be derived from these data. No measured savings.

**Fresh allocation probe.** Three fresh 3.13.3 processes. After imports, temporary store with eight synthetic pairs, handler fixture and default scheduler creation, start tracemalloc. Repeatedly take a fresh eight-turn snapshot, submit one manual-shaped request with one attributed result and wait for completion, 40 times. Full gc then get_traced_memory()[0] followed by gc.get_objects exact type counts. Repeat after shutdown/store close while holding scheduler, then drop scheduler. Excludes setup and native allocations. No archived findings generated. Deliberately exercises repeated snapshot references, not a frequency model of real use.

| Live traced bytes | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Before submit | 40 | 40 | 40 |
| After 40 | 470639 | 466537 | 467557 |
| Closed, still referenced | 469244 | 465125 | 466257 |
| Scheduler dropped | 29392 | 25273 | 26405 |

After 40 and after close, 32 jobs, 32 request keys, 32 DelegationRequests, 32 ContextSnapshots, 32 ContextRecords and 512 HistoryEntries. After dropping scheduler zero DelegationRequests. This demonstrates bounded retention under this workload. No leak inferred. Test replay, pinning and manual attachment before narrowing retained snapshots. Automatic detached jobs instead use metadata-only anchors with fitted evidence.

- Scheduler defaults 4 pending background, 8 foreground, 32 retained table, oldest eligible terminal eviction, detached TTL 900s checked on operations with pin protection. _finish clears publisher and attempts weak retirement, slotted executors can stay strong. Adapter replay 32 incarnations ×128 IDs, inference 256, remote worker 64 results. Host _recovered_sessions tracks incarnation keys without visible size cap. Probe churn before changing rebinding semantics.
- Interaction last_prompt, raw control/decision and recent entries, host last_request/assembly/audit and worker last_prompt/output can retain copies. A snapshot overrides recorded transient history. Automatic last_operation can retain compaction capture after finish, suppression and periodic dictionaries capped at 32 each. Evaluate opt-in diagnostics after identifying test and script readers. Preserve live pending buffers. Browser messageTimestampCache has no observed eviction.
- SemanticRecall per open store has three digest-indexed maps, each at most 64 candidate vectors of 512 doubles, 8 new encodes/search. Upper raw vector payload 786,432 bytes assuming 8-byte doubles, excluding dictionaries, framework and keys. Clear on store close. Encoder LRU one, diagnostic identity LRU 32. Archives reparse inside validated operations, no established long-lived full JSON cache. Measure locked read volume separately.
