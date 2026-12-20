# 7S8F0 restart

Start on main at `246f046ecdd0833fd7a1a7d87c4509741c066337`, app `59416aaae3698016f091f27eed3331a9f0b9e12b`. Brief f9aa76ad-42a5-4dde-8c08-8585c6e4205a. Single-session documentation audit only through F0-3. No production edits, personal data, dependency changes, model experiments without a recorded decision, or remote writes. Check the **last** entry below and [progress](STEP7S8F0_PROGRESS.md) before resuming. Later entries supersede earlier next actions.

## Reconcile before work

- Run `git rev-parse HEAD HEAD:app`, `git log --oneline 246f046..HEAD`, `git diff --cached --binary | shasum`, `git diff --binary | shasum`. Compare [baseline](step7s8f0/inventory.json) including all 54 working app file digests, installed distributions, model lengths, runtime and host. Preserve staged popup.py and index.html, eight working paths, local UI additions and all unrelated files. Never reset the index. Stage and commit with explicit F0 pathspecs and `git commit --only`.
- Compare `git ls-files --others --exclude-standard -z | shasum` (6,329 entries before F0) and `git ls-files --others --ignored --exclude-standard --directory | shasum` (34 collapsed). Exclude only new uncommitted F0 files. Inventory records counts by root and stream hashes to avoid publishing private filenames. No model holder or Akane service at entry. Check `ps -axo pid,rss,comm`, TCP listeners and `lsof -t` on each model on resume. Never stop another process.
- Use [matrix](step7s8f0/AUDIT_MATRIX.md). Keep completed and adverse observations. No repetition for a favorable result. Reread only evidence needed for unresolved claims. No live load scheduled. If interrupted during a probe, verify its terminal event and release before continuing. Never treat absent evidence as success.

## Entry

Environment captured. Next F0-1, trace actual runtime and failure paths against the development records. Then F0-2 and F0-3 within this same audit.

## F0-1 · Before deterministic checks at bf86eae

First unfinished action is the offline D1 check below in private scratch `/private/tmp/akane8f0.AtnMeDJy`. No resident owner, no patched code. Use tracked archive and synthetic data. Scope tests to lifecycle, native adapter, ownership, archive and recovery. Keep failures and inspect isolation before any repeat. Then complete source map.

D1 stopped after 41 tests + 11 subtests. The HTTP fixture reached a sandbox-denied bind on 127.0.0.1 port 0. Next repeat unchanged with permission for that ephemeral test listener, close via fixture. No external service or native inference.

## D1 complete

Unchanged selection with permitted loopback passed 96 tests and 32 subtests. Two known vocabulary skips in the model-free export. No real owner, model or app listener retained by the test command. See [verification](step7s8f0/VERIFICATION.md). Next close F0-1 and start the ledger.

## F0-1 complete · D2 next

Architecture and D1 recorded. First unfinished step F0-2 static package, GGUF directory, upstream and recorded-only guard analysis per progress. Then decide whether a disposable comparison could resolve the loader decision. No live inference initiated. Only F0 documents owned here.

## D2 complete · 9089712 · D3 pending

Clock advanced between 05:01 and 08:26 UTC. Rechecked HEAD, tree and both diff hashes, unchanged. Scratch base has the standard B observer patch only, no application change. D2 wheel, GGUF directory and offline observations in step7s8f0. First unfinished action prepare D3 per progress. Use exclusive ledgers LZ (explicit ON) then, only if safe and meaningful, ST (stock AUTO). Never rerun a terminal or interrupted ID. Check holders, guard records and end markers. No Qwen load.

## D3 ready · LZ next once

At 9089712 created and syntax checked compare_gemma.py, compiled file_pages.c with warnings as errors in T. B patch applies to T/base observer and fixture listener only. Symlink T/base/models to local models. From root use the command in [verification](step7s8f0/VERIFICATION.md) for LZ once after this checkpoint. If LZ.jsonl exists inspect instead. Confirm selection, guard, output, release, drained and no_holders before ST. Never infer a pass from process exit alone.

## 08:30 · LZ complete, ST once next

44e666b. LZ exit 0. 33 accepted checks, 7 clear holders, 5 normal stops, 1 release, empty drained, no_holders and complete. One file span selected. No reattempt. ST only next, with its own full guards per D3. Stop after ST, retain both records. No paired load.

## 08:31 · D3 finished, no further inference

Both LZ and ST exit 0. ST 32 accepted guards, seven holder checks clear, all stops normal, released, empty drain, no_holders and complete. Both processes exited, no pending lease or diagnostic. No retrial, paired load or CLI. Next offline verification of records, frozen source applicability, memory ledger, F0-3. Private T/base contains only observer and listener patch from B plus model symlink. Never apply to working product.

## 12:10 · Resumed at 44e666b

D1–3 complete. Reconciled worktree and holders. Next D4 per progress, new single-output reservation mechanism found during upstream review. Exclusive OUT once only with D3 protections. If OUT.jsonl exists inspect it and cleanup instead of relaunching. Then write native and memory records, close F0-2 and decide F0-3. No further cases planned.

## 12:15 · D4 complete at 320afbf

OUT exited 0. All three ledgers are terminal, verified offline. Both models clear after OUT, no service or diagnostic running. Preserve evidence and do no more native work in F0. Next finish F0-2 ledger and source comparison from saved observations, then F0-3 decisions.

## F0-2 complete

All measurements finished, no live native work. Scratch observer and fixture restored to the tracked base and scratch weight link detached. Do not replay them. Next F0-3, starting with the prioritized findings, target and adoption decision, then roadmap, next prompt, verification and handoff. Consult [ledger](step7s8f0/MEMORY_ACCOUNTING.md) and [upstream](step7s8f0/UPSTREAM_RESEARCH.md).

## F0-3 decision checkpoint

From 65e8fd8, findings, target and production plan ready. Remaining work is the text V1.0 roadmap, executable 7S8F prompt, final audit matrix, handoff and integrity/cleanup verification. No diagnostic or production step is pending.

## 13:40 · 9229e42

Verified unchanged baseline and no holders after a time gap. Revised roadmap written. Complete the last sections of NEXT_PHASE_PROMPT, matrix, handoff and final verification. No tests or native diagnostics need restarting.

## F0-3 complete · pre-closure

All requested deliverables written. Offline checks passed. Remaining action is the final audit-only Git and holder reconciliation, then stop. No production work authorized in this phase.

## Final · 2026-12-20 13:44 UTC · STOP

**No unfinished F0 task.** The [handoff](STEP7S8F0_SYSTEM_AUDIT_HANDOFF.md) is complete at `eed3e08084d725a83cd5967ae9056d18e14d2e47`. The first following local commit records closure only. Resolve it without embedding a self-referential commit hash.

```sh
git rev-list --first-parent --reverse eed3e08084d725a83cd5967ae9056d18e14d2e47..HEAD | head -1
git rev-parse HEAD HEAD:app
git log --oneline 246f046..HEAD
git diff --name-status 246f046..HEAD
git diff --cached --binary | shasum
git diff --binary | shasum
git ls-files --others --exclude-standard -z | shasum
git ls-files --others --ignored --exclude-standard --directory | shasum
PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_audit.py
```

| Check at closure | Expected |
| --- | --- |
| Tracked app | 59416aaae3698016f091f27eed3331a9f0b9e12b |
| Existing index · 2 | 8e4cc9d7d06cbed40db1977a21eab592d01f0038 |
| Existing work · 8 | cc4e9a1ff5bcf863bf7ac5b46acb8d3afd43d8c6 |
| Untracked · 6,329 | 5d71648301ce36efe4e25356736c361800581d5c |
| Ignored · 34 collapsed | ec1a31b4ae5632b7ad25645f1193fb110df09721 |

Both model holder queries empty with status 1. Process and TCP listener names clear of audit and application services. No outstanding native work. D1–D4 are closed. [Verification](step7s8f0/VERIFICATION.md) and [coverage](step7s8f0/AUDIT_MATRIX.md) are sufficient for review. Physical paired high water, actual cooperative continuity, later live recovery and sustained behavior remain explicit production gates. No default changed. Do not run the [7S8F prompt](step7s8f0/NEXT_PHASE_PROMPT.md) without a separate request.
