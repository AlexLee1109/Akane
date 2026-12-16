# Akane 7S6C · L1 conversation simplification

**PASS WITH LIMITATIONS · 16 December 2026.** C is complete. Gemma now separates adjacent public assistant replies while preserving the stored messages. The qualified instructions and routing text are unchanged. One guarded Gemma session completed all five checks. No weighted Qwen run. Stop at C.

## Implementation checkpoints

| Commit | Responsibility and change |
| --- | --- |
| `15154933` | Moved both Markdown files intact from app/ai to [conversation](../app/ai/conversation). character.py loads from its own package. Updated pyproject, diagnostics and the A.1 manifest. No duplicate resources. |
| `f3805f2d` | [InteractionModel](../app/ai/conversation/interaction.py) reads each source once at construction. Removed the overwritten acknowledgment pair on the spoken path. Retained the accepted quote, character-only cache and 64-token cap. Combined equivalent synthesis guidance branches. |
| `defbaf1f` | [decisions.py](../app/ai/conversation/decisions.py) pairs structured instructions with their schema. Removed GEMMA_INTENT_ONLY_TECHNICAL and INTENT_ONLY_FINAL_TECHNICAL, the task-status alias and an unused capability re-export. Migrated tracked G.2/G.5 and three test modules. Native R/D handling unchanged. |
| `7840bbb7` | Moved RecentDialogue from recent.py into interaction.py with snapshot precedence intact. [context.py](../app/ai/conversation/context.py) owns snapshot and continuation fitting alongside selected and automatic fitting. One shared row encoder preserves their distinct policies. |
| `21174c89` | [gemma.py](../app/ai/conversation/gemma.py) escapes entries individually, then joins adjacent public assistant content in the render copy. Added two [tracked tests](../tests/test_step7s6c.py). |

Kept the established module names for their importers. Historical clients directly import INTENT_ONLY_FINAL_SCHEMA. The instruction experiment patches _GEMMA_RUNTIME_FACT. Both remain. Archived runner snapshots belong to their historical revisions. B1/B2 remain removed and DelegationRequest.evidence_sources remains available.

## Frozen input and rendering

| Input | UTF-8 bytes | Gemma tokens | SHA-256 |
| --- | ---: | ---: | --- |
| character.md | 1,297 | 294 | `b30a7b55a8e15d67987b10667a09f6e83c3857e23662f7c29cbe6d9dd16fae9a` |
| conversation.md | 1,023 | 205 | `310830df820228065323a96b21132f8f5877f6702884565ff9ca31f57265e7e9` |
| Joined identity | 2,321 | 499 | `1da42ddb469c48cc652a976ce88485acf1260417ceb9bc5938d578bfad894031` |
| Native routing guidance | 720 | 136 | `4036ebea45b02519bd757e68e345d59fd073cfedcc9e6c6ff7bb6fa80494d93f` |

[Freeze](step7s6c/baseline.txt) matched through C2. C3 changed only the adjacent case there. The template flags continue_same_model_turn and continues_into_next suppress the turn boundary and Jinja trims row-leading whitespace. An interior paragraph break survives. `Got it.With care.` became `Got it.\n\nWith care.` in one model frame, 33 → 34 tokens. [Reopened B](step7s6c/reopen-before.txt) and [reopened C](step7s6c/reopen-after.txt) show 32 → 33. Both added only ID 108. Revision 1, separate reply IDs, attribution, consumption and native stops survived. Empty replies, quoted markers, sidecars, streaming and the 3,712 + 384 boundary passed. One more token triggered refitting.

## Qualification

| Check | Result |
| --- | --- |
| Source, archive and installed wheel | Same raw files and joined revision from an unrelated working directory. Verified actual import origins, both wheel members, CLI, help and 26 server routes. |
| Clean tracked Python | 248 passed +215 subtests without models. Eight skips include one new Gemma case. Linked 256 passed +215, no skips. |
| Maintained overlay on tracked app | 994 passed +464 subtests after migrating a stale historical loader patch. All prior IDs retained, including 738 workspace-only. Frontend 16/16. |
| B/D/F | 134 ordered records checked. 115 identical. [Paired comparison](step7s6c/paired.txt) explained all 19 token-count changes from adjacent replies. No other field changed. Two long histories each cost 97 extra tokens. |
| G.3 | 9/9 passed. Restored ordered subsets of 6 and 5 sources. Each of four required items appeared once in each reopened prompt. |
| [Weighted Gemma](step7s6c/weighted.txt) | One guarded residency, four R responses and one D. Ordinary chat, contextual follow-up, direct control and a reopened synthetic delivery all streamed to completion. Corrected boundary observed in native input. Analytical control admitted the exact request and acknowledged it. Cancelled before dispatch with scheduler paused. Both holder checks clear after release. |

## Complexity and ownership

| [A counting rules](step7s6a/baseline.md) | B | C |
| --- | ---: | ---: |
| Tracked app paths / source files / Python files | 69 / 67 / 59 | 68 / 66 / 58 |
| Python lines / all source lines / nonblank | 14,962 / 18,976 / 17,058 | 14,974 / 18,988 / 17,066 |
| Classes / functions / methods | 143 / 204 / 448 | 143 / 207 / 448 |
| Functions and methods / public callable count | 652 / 352 | 655 / 354 |
| Internal Python edges | 237 | 235 |
| Conversation source files / lines including Markdown | 11 / 2,648 | 12 / 2,682 |
| Conversation Python files / lines | 11 / 2,648 | 10 / 2,660 |
| Resource copies / loading implementations / joins | 2 / 1 / 1 | 2 / 1 / 1 |
| L1 assembly entry points / dialogue row encoders | 1 / 3 | 1 / 1 |
| Audited routing aliases / standalone forwarding wrappers removed | 3 / 0 | 1 / 0 |

The net increase is 12 production lines. The 22 Markdown lines moved. Interaction shrank from 587 to 518 lines while context grew from 534 to 628. The new functions are json_protocol, prepare_snapshot and _dialogue. Public callable count measures names, not an API guarantee. No native memory saving claimed.

## Acceptance

| Gate | Verdict | Evidence or limit |
| --- | --- | --- |
| Prompt-resource ownership | PASS | One packaged location |
| Effective prompt preservation | PASS | Frozen bytes, messages and token sequences with isolated C3 delta |
| Source archive parity | PASS | Committed exports matched |
| Wheel parity | PASS | Installed resources verified independently |
| Prompt assembly consolidation | PASS | Shared ordering, distinct budgets and fallback |
| Routing alias consolidation | PASS WITH LIMITATIONS | Historical schema import retained |
| Dialogue ownership | PASS | Interaction owns transient dialogue and streaming |
| Adjacent assistant rendering | PASS | Actual template, reopen, near-capacity and weighted checks |
| Context and evidence preservation | PASS | All deltas accounted for, ordered evidence retained |
| Authorization preservation | PASS | Host gate intact, exact task admission observed |
| Persistence preservation | PASS | Synthetic withdrawal, locked consumption and restart regressions |
| Native compatibility | PASS WITH LIMITATIONS | Bounded Gemma only, synthetic historical finding |
| Regression verification | PASS | Clean, linked, maintained, frontend and reference checks |
| Workspace preservation | PASS | Original tracked diff and untracked path set preserved, local migrations recorded |
| Readiness for 7S6D | PASS | Separate authorization required |

## Repository and next step

Started main +18 at `5de59b0e9111ba8e291c8722bce46e5b9f250e1f`, app `7620ca3ffc19bd7688a81e38ac9abe74e8233e0f`. Last production HEAD `21174c89d2910d315ae677deb24e734c5ea2aca1`, app `690a28ffe49d6e7b5ad2f0e05ae136b9a0948c77`. The closing documentation checkpoint is its direct child on main (+24). The original nine edits (+501/−139) retain binary diff SHA-1 `955e5fe418643d1a86d0cc6651da90c2a1f74416`. All 6,330 original untracked paths remain. [Workspace-only reader changes](step7s6c/workspace.patch) are already applied to 23 scripts and four tests. These files remain untracked. Purge helper and ignored appearance checksums matched. Local reset, forgetting and UI changes remain unqualified.

**7S5 remains ISSUES.** [All 35 dispositions](STEP7S5_ISSUES.md#g6-final-disposition--december-15-2026) stand. G.6 primary routing 2/2, delivery 0/2 under pressure, both foreground restorations successful. Separate success, restart and cancellation evidence stands. T05 and J04 remain open. Missed delegation, ambiguous retries, arithmetic and synthesis errors, incomplete answers, attribution errors, false saves, unsupported offers, process language and awkward dialogue remain risks. No general intelligence improvement established. Concurrent residency, denied restoration followed by later recovery, distribution assets and live macOS UI remain unqualified.

[Progress and commands](STEP7S6C_PROGRESS.md). After separate authorization, record fresh HEAD, index and local inputs, verify the C app tree, then inventory [D1](step7s6a/plan.md) callers of BackgroundIntelligence, task limits, state views and BackgroundWorker. Migrate fixture consumers before retiring the concrete handler. Keep task authorization in the host. D has not started.
