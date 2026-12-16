# Akane 7S6F · Shared native inference

**PASS WITH LIMITATIONS · 16 December 2026.** One protected real-model journey reached durable delivery, follow-up and reopen. **Synthesis fidelity remains ISSUES.** Gemma reversed a budget surplus. E reproduced the same error on the same input. This checkpoint qualifies the engineering change for G. It does not qualify answer reliability.

## Checkpoints and scope

| Revision | Result |
| --- | --- |
| 4463a5b069fafa480cb57dc69b2053d9b9976fe1 | Entry on main, even with origin/main. App 87cae43db2451b581a41b49d3b418b379a608b34. Includes the previously local reset, forgetting and purge changes after E. |
| be5d7ed | [E freeze](step7s6f/native.jsonl) and matched weighted controls on b182634d, following qualified E production 2030dcce |
| 0f0870a | F1 execution, protocols, contract and cancellation migration |
| d3dc981efc2e7e5f447e7a94b9eee15744444ab9 | F2 and final production. App 9cc9c0ba7a90e0bd375cee948938a247ccfa31b5 |
| 58ec2f3 | [Qualification evidence](step7s6f/qualification.jsonl) and [progress, commands and entry fingerprints](STEP7S6F_PROGRESS.md) |
| This handoff | Documentation only. Main five commits ahead of the entry remote, no push. |

## Physical result

Complete tracked app trees grouped by directory. The ignored personal store, weights and workspace artwork are outside these trees.

```text
Before · 4463a5b0
app/                    __init__.py __main__.py server.py
app/ai/                 __init__.py __main__.py contracts.py host.py prompt_diagnostics.py provenance.py terminal.py
app/ai/background/      __init__.py l2_memory.py remote_worker.py residency.py
app/ai/conversation/    __init__.py cancellation.py character.md character.py context.py conversation.md decisions.py events.py gemma.py interaction.py model.py native.py
app/ai/memory/          __init__.py compaction.py context.py files.py findings.py maintenance.py memory.py retrieval.py storage.py
app/ai/reasoning/       __init__.py findings.py reasoning.py remote.py scheduler.py tasks.py
app/companion/          __init__.py memory_reset.py migrate_storage.py next_adapter.py relocate.py server.py
app/core/               config.py gguf.py
app/secrets/            local_secrets.py.example
app/ui/                 assets.py popup.py
app/ui/static/          akane.icns app.js background-tasks.js index.html runtime-settings.js styles.css subtitles.js

After · d3dc981
app/                    __init__.py __main__.py server.py
app/ai/                 __init__.py __main__.py contracts.py host.py terminal.py
app/ai/background/      __init__.py remote_worker.py
app/ai/conversation/    __init__.py character.md character.py context.py conversation.md decisions.py interaction.py
app/ai/inference/       __init__.py cancellation.py model.py resources.py templates.py
app/ai/memory/          __init__.py compaction.py context.py files.py findings.py maintenance.py memory.py retrieval.py storage.py
app/ai/reasoning/       __init__.py findings.py reasoning.py remote.py scheduler.py tasks.py
app/companion/          __init__.py memory_reset.py migrate_storage.py next_adapter.py relocate.py server.py
app/core/               config.py
app/secrets/            local_secrets.py.example
app/ui/                 assets.py popup.py
app/ui/static/          akane.icns app.js background-tasks.js index.html runtime-settings.js styles.css subtitles.js
```

| Retired paths under app | New owner and consolidation |
| --- | --- |
| ai/conversation/{model,native}.py, core/gguf.py | inference/model.py owns typed prompts, capacity, bounded GGUF parsing, file identity and role checks from config, Metal binding, shared public token decoding, metrics and sampler cleanup. |
| ai/conversation/gemma.py, ai/prompt_diagnostics.py | inference/templates.py owns rendering, spoken wire, Qwen protocol verification, reserved-token checks and scoped render evidence. Conversation chooses the dialogue and routing policy. |
| ai/conversation/cancellation.py | Moved to inference/cancellation.py. Same signal, earliest cause, token and turn owner. |
| ai/conversation/events.py, ai/provenance.py | Existing ai/contracts.py absorbs streamed events, attribution and decision data so both layers can use them without importing conversation policy. |
| ai/background/{l2_memory,residency}.py | inference/resources.py combines pressure and holder checks, role acquisition, lazy worker and per-companion handoff, overlap and restoration. The adapter still coordinates active turns, recall, shutdown and host installation. |

Ten superseded paths removed, five inference files including the package marker. No forwarding modules. The existing app.ai* package declaration covers inference. Source, tests, diagnostics, patch targets and local scripts migrated. Historical snapshots retain their original imports.

H.1 keeps the two Markdown sources, package marker and context.py, combines character.py and interaction.py into dialogue.py and takes decisions.py to routing.py. H.2 reviews the six reasoning and nine memory files. Task contracts and remote transport have distinct consumers and lifetime rules. H.3 retires background/{__init__,remote_worker}.py only after verifying a replacement installed separate-host CLI. G owns core and companion retirement. No new reasoning module.

### Complexity under A’s counting method

| Production measure | Qualified E | Actual entry | F |
| --- | ---: | ---: | ---: |
| Tracked app paths | 58 | 59 | 54 |
| Source files | 56 | 57 | 52 |
| Python files | 48 | 49 | 44 |
| Python lines | 15,351 | 15,561 | 15,584 |
| All source lines | 19,365 | 19,794 | 19,817 |
| Nonblank source lines | 17,386 | 17,805 | 17,815 |
| Classes | 142 | 142 | 143 |
| Functions / methods | 233 / 454 | 234 / 457 | 238 / 466 |
| Combined | 687 | 691 | 704 |
| Public callable names | 362 | 365 | 375 |
| Internal dependencies | 182 | 183 | 161 |

Conversation Python fell from 10 files / 2,672 lines to 5 / 1,505. Background fell from 4 / 539 to 2 / 47. Inference has 5 / 1,945. The adapter shed 109 lines. LocalResidency, validation and explicit handoff callbacks cost one class, 13 net callables and 23 net lines overall. Five fewer files and 22 fewer edges are the measurable reductions. The extra committed memory_reset.py accounts for 44 versus the provisional 43 upper bound. Folding that purge operation into native execution, mixing authenticated transport with scheduling or absorbing a lifecycle boundary to hit a count would cross the phase boundaries. No native memory savings inferred.

| Implementation count and unit | Entry | F |
| --- | ---: | ---: |
| Metal binding constructor | 1 | 1 |
| Guarded role factory bodies, eager Qwen, Gemma, lazy Qwen and remote | 4 | 1 |
| GGUF parsers / file-set validators | 1 / 1 | 1 / 1 |
| Native cancellation systems | 1 | 1 |
| Sampling paths, ordinary completion, spoken and private-to-final | 3 | 3 |
| Explicit seed setup sites / sampler teardown implementations | 2 / 1 | 1 / 1 |
| Public token-ID decoding loops | 2 | 1 |
| Local calibrated policies / load guards / running guards | 1 / 1 / 1 | 1 / 1 / 1 |
| Lazy and foreground residency state machines / implementation files | 2 / 2 | 2 / 1 |
| Independent model owners | 2 | 2 |

## Execution and authority

Settings supplies configured files and hints. Inference checks eligibility, distinct inodes, bounded metadata, role and actual binding capabilities. Configured contexts retain the minimum of 2,048. Exact allocated size is checked for lazy Qwen and restored Gemma as in E. Eager and legacy shared paths retain their original semantics. Startup unwinds in reverse order. Each independent model keeps its slot, context, RNG, grammar, sampler and metrics. No global lock or third owner. The scheduler still owns cancellation policy and deadlines.

Gemma 4 E4B QAT UD-Q4_K_XL uses 4,096, thinking off, native R/D, 256 spoken including decision, 64 acknowledgment and 384 continuation. Ordinary sampling uses temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 and repeat 1.05. Qwen3.5-9B Q4_K_M uses 2,048, qualified thinking, 1,024 private positions including boundary, 72 seconds, 256 final and 120 seconds total. Its sampling uses 1.0, 20, 0.95, 0 and 1.0 respectively with presence 1.5. No seed default change. Gemma releases only the grammar at the verified reply prefix. Qwen closes the private sampler before structured final generation. Distinct stops, timeouts, cancellation, capacity, incomplete and failure outcomes remain observable.

Observed llama-cpp-python 0.3.38 and Metal. Same GGUFs (4,215,695,776 and 5,680,522,464 bytes), mmap, full layer offload, flash attention, KQV and operation offload, Q8_0 K/V, batches 512/256 and six threads each. Automatic asynchronous delegation, lazy worker and guarded overlap capability remain default. Weighted runs explicitly used sequential mode.

The host authorizes the exact current request. The scheduler reserves work, the store commits acknowledgment, then the host publishes. In sequential mode Gemma closes before Qwen admission. The worker validates and releases Qwen, attempts foreground restoration, then archives the validated finding before ready publication. The host pins, revalidates, synthesizes, commits the continuation and consumes once. No persistence lock spans inference. Failed restoration remains deferred with the five-second retry and later revalidation. Cold-start failures other than cancellation retain the 60-second cooldown. Failed release blocks reuse. Shutdown signals, drains and joins before owner closure.

## Verification

| Check | Result |
| --- | --- |
| Focused | 206 entry, 393 plus 3 new in F1, 507 in F2. Existing assertions retained. Seven new tests cover binding arguments, partial construction, reset exclusion, handoff context mismatch rollback, sampler timeout and partial teardown. |
| Clean / actual vocabularies | 304 passed with eight vocabulary skips / 312 passed, 215 subtests each |
| Maintained overlay | 1,050 passed and 464 subtests. All 1,043 E IDs and the exact 738 workspace-only IDs retained. |
| Frontend / distribution | 16 Node passes. All 100 tracked app, test, script and build inputs matched both exports. All 44 Python modules matched the offline wheel and installation. Source and installed AI and remote worker CLI help passed. Retired modules absent. |
| Actual Gemma and Qwen vocabularies | [Freeze](step7s6f/freeze.py) matched bytes, token IDs, templates, schema, sampler and policy. Adjacent assistants 32 input, qualified worker 243, plain worker 245. C's 21 rows matched exactly including 294 character, 205 conversation, 499 joined and 136 routing tokens. |
| Ordered B/D/F | 46 + 38 + 50 matched E excluding only top-level timing fields. C's 19 intentional count changes retained. |
| G.3 recovery | 9/9. Variable IDs gave 1,547/1,536. Fixed IDs matched E at 1,530/1,535, bounds 6/5 and each required occurrence once. Context fitting, reservations, adjacent assistants and historical evidence preserved. |
| Persistence | All 20 synthetic byte rows matched. Migration recovered 43 forward and 42 rollback hard exits. Startup fences, collision, journal, lock, permission and rollback regressions passed on disposable data. |

### Actual weights and quality

[Matched driver](step7s6f/weighted.py) and [public results](step7s6f/qualification.jsonl). One matched control per role and build, one F integrated run. One additional E decoder control isolated the observed synthesis error. No pressure injection or success-seeking reruns.

- **Gemma, seed 320.** Same seven public results on E and F, normal stops. It acknowledged the lopsided sky, recalled the watercolor, identified as Akane, and gave a direct one-sentence extension answer. Five direct turns and free analytical delegation followed the intended routes. The acknowledgment matched the authorized request and was cancelled before dispatch in this isolated control. Streams matched persisted replies. No private or routing leakage observed.
- **Attribution.** Both builds answered “My preferred tea is jasmine tea.” The preference was correct and the speaker wrong. Approved source and transcript survived reopen. Six prompt hashes matched directly. The 995-token recall prompt contains the source timestamp. Vocabulary replays with the same four earlier exchanges and two controlled timestamps matched between builds at each timestamp. Changing only the timestamp changed the hash.
- **Synthetic synthesis.** Gemma preserved the explicitly supplied validated press finding, including Pine $69, Lake $75, $3 spare and $6 saved. This control used no live Qwen delivery.
- **Qwen, seed 84121.** Both real press workers received the exact authorized task, identical 243-token input and schema, used 1,023 private positions, reached the application budget boundary, then produced 41 final tokens and stopped normally. Same valid and correct finding with all four figures. No private text published.
- **Actual B journey, 80.4 seconds.** Free D, saved acknowledgment, Gemma release, Qwen load, 272 input, 1,023 private, 97 final, normal stop. Qwen chose Pine alone at $93 with $7 left, rejected Cedar for 12 seats and Oak at $103. It omitted Cedar's $72 total. Qwen closed at 70.87 s, Gemma was resident at 73.25 s and ready at result. Archive preceded ready publication. The 1,319-token synthesis input contained the full validated finding and exact user task.
- **Fidelity failure.** Gemma said “Pine seats qualify. The total for Pine is $93, and the winning margin is $7 over the budget.” It reversed the sign and omitted both alternatives. With the same synthesis input, stops, seed and 384 reserve, E produced the same wrong sentence and 25 samples. This isolates a pre-existing decoder failure for this input. No matched E end-to-end claim.
- **Delivery.** One pin, two validation calls and one consumption. Ordinary follow-up “Moss” satisfied the one-name request. HTTP and stored state agreed. Reopen retained revision 2, version 3, one receipt, one continuation and zero pending findings. Holders and leases cleared.

The policy still budgets 5,632 + 7,680 + 1,536 MiB with 512 MiB cold allowance, 10% availability, worker swap/pageout growth limits 0/8 MiB and resident foreground 32/32 MiB. Peak sampled pressure was 1 on both Qwen comparisons and B. Minimum observed VM pool bytes were 6,274,711,552 on E, 6,113,083,392 on F and 6,358,122,496 on B. Respective swap growth was zero and pageout growth 1.61, 2.94 and 6.86 MiB. Standalone Gemma released both builds at pressure 1. These are host observations. Metal allocations were not measured.

### User-observed pre-7S7 baseline

Preserve as observations of dryness. Both instruction files, sampling and response style stayed unchanged.

| User | Akane |
| --- | --- |
| Hello | Hello. |
| What are you doing | I'm just hanging out, enjoying the conversation. |
| Do you like who you are? | Yeah, I'm pretty happy with who I am. It's... well, it's me. |
| Who are you? | I'm Akane. I'm a virtual AI companion. |

## Independent verdicts

| Area | Verdict | Scope |
| --- | --- | --- |
| Native behavior freeze | PASS | E controls and deterministic baseline |
| Physical inference migration | PASS | Five principal files |
| Conversation native-path retirement | PASS | All five superseded paths gone |
| Shared construction | PASS | Role factory and failure rollback |
| GGUF validation | PASS | Eligibility, malformed, unsupported, wrong role, alias and context cases |
| Family templates | PASS | Both actual vocabularies |
| Generation contracts | PASS | Separate outcomes, strict masks, EOG, prefix and capacity tests |
| Sampler lifecycle | PASS | Stop, cancel, disconnect, deadline, failure and partial cleanup |
| Cancellation | PASS | Attribution, loading, generation and queued/active shutdown |
| Resource policy | PASS | Unchanged thresholds, denial and monitor tests |
| Residency | PASS WITH LIMITATIONS | Concurrent execution covered deterministically only |
| Native ownership | PASS | Independent leases, isolation and closure |
| Protected sequential execution | PASS | No overlapping holders observed |
| Restoration | PASS WITH LIMITATIONS | Real success, denial and later retry only deterministic |
| Weighted Gemma compatibility | PASS | Seven bounded controls |
| Weighted Qwen compatibility | PASS | Real schema-valid stopped generation |
| Integrated weighted execution | PASS | One protected delivery and reopen |
| Conversational quality preservation | PASS WITH LIMITATIONS | Matched small sample, attribution and dryness remain |
| Analytical quality preservation | PASS WITH LIMITATIONS | Correct matched press result, incomplete B totals |
| Synthesis fidelity | ISSUES | J04 reproduced on both decoders |
| Persistence preservation | PASS | Byte references, recovery and durable consumption |
| Regression verification | PASS | All required suites and exports |
| Workspace preservation | PASS | Entry index, working changes and local reader reversal checked |
| Readiness for G | PASS WITH LIMITATIONS | Engineering checkpoint only |

## Workspace and stop boundary

Both staged UI paths (+80) and seven unstaged paths (+463/−159) match entry byte for byte, including both versions of popup.py and index.html. Combined binary diff SHA-1 with eight-digit Git abbreviations is 4ea8b44649fe399420e12835d77587d817cbbc1b. Same 6,328 untracked paths. The [reversible patch](step7s6f/workspace.patch) records 106 local consumer migrations. Scratch reversal recovered all 142 original readers and E's reverse check passed. Native reset, allocation checkpoints, prefix preparation, sampler release and guard bodies matched entry. Artwork, appearance, icons and purge helper passed checksums. No real store contents inspected. Private app/memory and .akane-storage stayed in place, data absent. No cutover or live purge.

[7S5 remains ISSUES](STEP7S5_ISSUES.md). All 35 dispositions stand, including T05 reliability, J04 fidelity, missed delegation, ambiguous retries, arithmetic and incomplete analysis, attribution, false saves, unsupported offers, public process language, awkwardness and legacy persistence limits. Real concurrent residency, denied-then-recovered hardware restoration, live macOS UI, missing distribution assets and unrestricted reliability remain unqualified.

**Stop at F.** Next authorized unit would be [G1](step7s6a/plan.md), consolidate configuration under app/config, migrate settings consumers including launchers and scripts, and remove the ignored headers keyword after caller migration. Preserve inference-owned GGUF checks. Verify environment, local, bare, preferences and default precedence, qualified thinking, routing overrides, shared/remote and concurrency flags, restart, bad headers, path collisions and rollback. G has not started.
