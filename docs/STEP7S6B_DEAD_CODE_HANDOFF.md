# Akane 7S6B · Verified dead code and obsolete infrastructure

**PASS WITH LIMITATIONS · 15 December 2026.** Two unused import bindings removed in separate commits. Keep the public evidence property. No production file or infrastructure component qualified for removal. Stop here. C1 needs separate authorization.

## Changes

| Candidate | Decision | Evidence |
| --- | --- | --- |
| B1 · [background/native.py](../app/ai/background/native.py) | Removed the import at former line 17 in `b63c83e3` | No read, type annotation, dynamic lookup or downstream re-export dependency found. The earlier contracts import already loads provenance. Its exported SourceAttribution remains the same class. |
| B2 · [continuity/task_findings.py](../app/ai/continuity/task_findings.py#L15) | Removed UUID from line 15 in `0cfe3ce6` | No runtime, annotation, import or dynamic consumer found. Private finding storage still uses uuid4 to preserve foreign archives and json_store validators for stored identities. |
| B3 · [contracts.py](../app/ai/contracts.py#L300) | Retained DelegationRequest.evidence_sources | The packaged contracts module explicitly exports the class. Native and detached code used the property until 5434b269. Current app, tests, launchers, scripts, serialization and documents reveal no active caller. External retirement is unconfirmed. |

The two removed names were observable as incidental Python module attributes. No supported use was found. The B3 property is reachable through a public request type. A synthetic import and serialization check showed that it returns task evidence plus authorized detached context and does not enter dataclass fields or asdict. The required finding prefix includes the generated origin and task evidence. The worker adds the actual fitted subset. Ordered validation, receipt binding and exact recovery remain intact. The two accessors have different meanings.

Exact production changes from `git diff -U0 e22d5b43 0cfe3ce6 -- app` with hunk headings abbreviated

```diff
--- a/app/ai/background/native.py
+++ b/app/ai/background/native.py
@@ -17 +16,0 @@
-from ..provenance import SourceAttribution
--- a/app/ai/continuity/task_findings.py
+++ b/app/ai/continuity/task_findings.py
@@ -15 +15 @@
-from uuid import UUID, uuid4
+from uuid import uuid4
```

## Inventory

Recounted each tracked export using the [A counting rules](step7s6a/baseline.md). The native executor no longer imports provenance directly. The UUID edit kept the standard library import and changed no physical count. No native memory savings measured or inferred.

| Metric | A | B |
| --- | ---: | ---: |
| All tracked app paths | 69 | 69 |
| Production source files | 67 | 67 |
| Python files | 59 | 59 |
| Python physical lines | 14,963 | 14,962 |
| Total source lines | 18,977 | 18,976 |
| Nonblank source lines | 17,059 | 17,058 |
| Classes | 143 | 143 |
| Functions and methods | 652 | 652 |
| Internal Python edges | 238 | 237 |

## Verification

See [progress and commands](STEP7S6B_PROGRESS.md). All counts below are passes unless specified. Focused runs overlap the full suites.

| Scope | Result |
| --- | --- |
| B1 parent and edited overlay | 69 tests + 26 subtests each. Clean and linked suites on both matched the final results. |
| B2 parent and edited overlay | 217 tests + 94 subtests each. Two synthetic orphaned archives retained exact bytes and distinct UUID4 names on both revisions. |
| B3 parent and final | Public import, reflection and serialization probes passed. Accepted a fitted subset and exact recovery. Rejected wrong order, duplication, foreign evidence and recovery with missing or extra evidence. |
| Final clean export without models | 247 tests + 215 subtests, 7 conditional vocabulary skips |
| Final clean export with local vocabularies | 254 tests + 215 subtests, zero skips |
| Final maintained overlay on tracked production | 992 tests + 464 subtests. Both collected sets matched A including 738 workspace-only IDs. |
| Frontend | 16/16 Node tests |
| Real vocabulary, synthetic cases | All 134 ordered normalized rows matched [G.6](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) hashes across B/D/F (46/38/50). G.3 passed 9/9. Both reopen cases restored ordered bindings (6 and 5) and each required item once. Variable identifiers affect token lengths. |

## Acceptance

| Gate | Verdict | Basis |
| --- | --- | --- |
| B1 unused import removal | PASS | Exact single deletion and successful model-free import |
| B2 UUID binding compatibility | PASS | No supported reader identified, same UUID generation and validation |
| B3 evidence_sources compatibility | PASS WITH LIMITATIONS | Retained, removal safety outside the repository unknown |
| Production behavior preservation | PASS | Two import edits only. All fixed reference records matched. |
| Authorization preservation | PASS | No changes to user text, host gates, source checks or scheduler order. Origin and retry controls passed. |
| Persistence preservation | PASS | Identity, malformed receipts, isolation, withdrawal, locked consumption and restart tested on synthetic stores |
| Native lifecycle preservation | PASS WITH LIMITATIONS | No lifecycle, configuration, guards or sampling changes. Fixture coverage only for weighted execution paths. |
| Regression verification | PASS | Maintained, clean, vocabulary and frontend baselines reproduced |
| Workspace preservation | PASS | Scoped commits, pre-existing diff and path list matched, selected local checksums unchanged |
| Readiness for 7S6C | PASS | Begin C1 only after separate authorization |

## Repository and remaining limits

Started main +15 at `e22d5b437476e44cf39dea21feff389ea78a5378` with app tree `472b355ac65a5cf36b145627e66376d1c0dbbe70`. Final production HEAD `0cfe3ce606020271095f880c4ab1a534fac2bc32` (+17). The closing documentation commit adds only this handoff and progress on main (+18). Its app tree remains `7620ca3ffc19bd7688a81e38ac9abe74e8233e0f`. Index empty at entry and between checkpoints. Original nine edits (+501/−139), binary diff SHA-1 `955e5fe418643d1a86d0cc6651da90c2a1f74416`, 6,330 untracked paths, purge helper and ignored appearance inputs preserved. No data, preferences, secrets, weights or unrelated work committed. Forgetting, context reset, missing distribution assets and live macOS UI remain outside this qualification.

**7S5 remains ISSUES.** [All 35 dispositions](STEP7S5_ISSUES.md#g6-final-disposition--december-15-2026) stand. G.6 primary delivery remained 0/2 under pressure with both foreground restorations successful. Separate success and cancellation evidence stand. T05 reliability and J04 fidelity remain open. No new weighted inference or hardware qualification.

## Next authorized starting point

For [C1](step7s6a/plan.md), capture fresh HEAD, index, local changes and ignored inputs. Check the B app tree above. Freeze both packaged Markdown files, their joined prompt bytes, identity and hashes before touching resource paths. Follow the [audited owners](step7s6a/owners.md) and verify archive and wheel parity before retiring old locations. C has not begun.
