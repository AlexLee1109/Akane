# Akane 7S6A · Architecture and simplification audit

**PASS WITH LIMITATIONS · 15 December 2026. Ready for separately authorized 7S6B.** No production change, deletion, prompt edit, dependency change or migration. The first safe change is a single unused import. No complete production file is proven dead. The main simplification opportunity is to move task and native lifecycle work out of the 1,305-line application adapter and keep the 1,372-line host focused on authority.

**Start B** by recording fresh HEAD, index, local diff and ignored inputs. Check the app tree against `472b355ac65a5cf36b145627e66376d1c0dbbe70`. In a clean implementation scope recheck consumers, then remove only `from ..provenance import SourceAttribution` at `app/ai/background/native.py:17`. Run step7s5c, native_background (workspace overlay), async_delegation and clean regressions. Checkpoint it independently. Then consider the unused UUID binding in task_findings and the externally visible evidence_sources property under the [candidate gates](step7s6a/candidates.md). About five internal lines across three candidates if compatibility clears. No quota and no projected native memory saving.

## Baseline and scope

Started main +14 at `863dfbcb21e30cfc2df2a6842914178e39522ae2`, direct child of `5aa091bce841f1b647c6980c10e4942ee0747983`. No app difference. Empty index. Nine modified files (+501/−139) and 6,330 untracked paths, one fewer than G.6 reported. Different local diff fingerprint despite matching line counts. Preserved current state. [Local changes and settings](step7s6a/application.md) include full forgetting, native context reset, untracked purge helper, five ignored appearance assets and missing distribution resources. Audit subject is a tracked archive. Local changes are separate, unqualified work.

| Observation | Result |
| --- | --- |
| [Production inventory](step7s6a/inventory.tsv) | 59 Python files / 14,963 lines, 67 source files / 18,977 lines, 17,059 nonblank. All mapped. |
| [Complexity and memory](step7s6a/baseline.md) | 143 classes, 652 functions/methods, 238 Python edges, two nontrivial components including deferred/type imports. Three synthetic 40-job runs retained 32 snapshots while scheduler held, zero requests after dropping owner. G.6 ordinary idle RSS 4,443,152 KiB, separate supplemental post-close 260,208 KiB. |
| [Verification and test ownership](step7s6a/verification.md) | Clean 247 +215 subtests with seven vocabulary skips, linked 254 +215. Node 16/16. Local 992 collected. Full local test overlay on tracked app 992 +464. 738 local-only. All 134 normalized B/D/F records matched and G.3 ran linked. |

## What must survive

[Current graph and entrances](step7s6a/execution.md) · [imports](step7s6a/imports.tsv) · [contract boundaries](step7s6a/boundaries.md) · [state](step7s6a/state.tsv)

- One real FastAPI integration, plus compatibility ASGI access, popup, diagnostic terminal, remote worker and offline migration commands. No development trees needed for diagnostic, prompt and route construction. Actual clean UI distribution still needs asset reconciliation and live macOS checks.
- Host authorizes exact current text. Scheduler reserves, host persists acknowledgment, then publishes work. Qwen returns a strictly validated finding. Protected sequential handoff exits and attempts Gemma restoration before archive and ready publication. Pin and revalidate at delivery. L3 owns locked consumption, withdrawal and restart. Never remove a later check because an earlier check passed.
- [Native ownership](step7s6a/native.md) retains Gemma 4 E4B QAT 4096 thinking off and Qwen3.5-9B Q4_K_M 2048 deliberate, 0.3.38, unchanged instructions, sampling, budgets, guards and independent owners. Automatic on with explicit off, lazy loading. Source defaults guarded concurrency on. G.6 explicitly selected sequential. Neither safe concurrent residency nor actual denied restoration followed by later success is qualified.
- [Migration design](step7s6a/storage.md) must first resolve DATA_DIR legacy collision. Current adapter rejects the intended root data/ as its active store. Preserve that protection for legacy payloads. Offline, locked, journaled, byte-preserving cutover with one writer and verified rollback. No private JSON read for this audit.

## Decisions

| Audit dimension | Verdict | Boundary |
| --- | --- | --- |
| Inventory completeness | PASS | Tracked counts and 67 destinations reconciled |
| Dependency mapping | PASS WITH LIMITATIONS | Dynamic UI, external imports and launchers can escape static analysis |
| Ownership mapping | PASS | Explicit task, persistence and native owners |
| Dead-code identification | PASS WITH LIMITATIONS | Two safe bindings, property compatibility check, no proven dead file |
| Redundancy identification | PASS | Alias identities, overwritten acknowledgment construction and matching digest encoding verified |
| Native lifecycle understanding | PASS WITH LIMITATIONS | Code, fixtures and G.6 measurements, no new weighted qualification |
| Persistence understanding | PASS WITH LIMITATIONS | Metadata and synthetic stores, legacy provenance incomplete |
| Configuration understanding | PASS | Resolved defaults and override precedence, no local secret values inspected |
| UI integration understanding | PASS WITH LIMITATIONS | Static, Node and HTTP evidence, live window and missing assets outstanding |
| Development artifact understanding | PASS WITH LIMITATIONS | Untracked history and external consumers need archival review |
| Regression coverage mapping | PASS WITH LIMITATIONS | Module and ID sets verified, assertion equivalence required before retirement |
| Target architecture quality | PASS WITH LIMITATIONS | Concrete proposal, import and race checks needed during implementation |
| Migration safety | PASS WITH LIMITATIONS | Design only. Conflict, crash and downgrade tests gate use |
| Readiness for 7S6B | PASS | Scope restricted to evidenced candidates |

## Implementation sequence

[Proposed tree and every old-to-new owner](step7s6a/owners.md) · [Ordered units, rollback, checks and roadmap](step7s6a/plan.md)

1. **B** remove confirmed unused bindings first. Keep external aliases and active protocols.
2. **C** consolidate prompt assembly and routing aliases. Real Gemma template continuation flags joined separate assistant rows at “Got it.With”. Test a rendering-only separator separately, preserving stored identities.
3. **D** move the test handler out after caller migration. Centralize task-state derivation, keep pin, cancellation and publication ordering.
4. **E** separate file primitives and locked profile operations. Reconcile legacy readers and prove data cutover on copies first.
5. **F** share native construction and resource policy. Keep family-specific samplers, independent leases and guarded retry.
6. **G** retire core and companion once needed responsibilities and consumers move. Keep one config, server and application startup path, separate UI and session authority.
7. **H** verify migration, preserve meaningful workspace assertions in clean exports, archive historical material responsibly, verify actual packaging and repeat measurements.

**7S5 remains ISSUES.** [All 35 dispositions](STEP7S5_ISSUES.md#g6-final-disposition--december-15-2026) stand. Engineering PASS, security PASS on tested paths, architectural readiness PASS WITH LIMITATIONS. [G.6](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) recorded routing 2/2, exact admission 2/2, primary delivery **0/2** due to pressure with both foreground restorations successful. Separate improved-headroom delivery consumed once and survived restart with recall. Separate active cancellation succeeded. T05 and J04 remain open. Missed delegation, ambiguous retry, arithmetic errors, incomplete answers, inversion of correct findings, misattribution, false saves, unsupported offers, public process language and awkward conversation remain limitations. Unrestricted daily use and consequential autonomy remain unqualified.

[Progress](STEP7S6A_PROGRESS.md) · [Commands and probes](step7s6a/commands.md). Stop at this local audit checkpoint.
