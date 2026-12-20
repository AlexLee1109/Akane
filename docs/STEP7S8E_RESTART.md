# 7S8E · Native CPU/Metal execution optimization

## Final state · COMPLETE through E7

**PASS WITH LIMITATIONS for investigation. Production adoption BLOCKED. Stop here.** [Handoff](STEP7S8E_NATIVE_EXECUTION_HANDOFF.md) `87fde572aac40f81defd50e4dd67b918d00fb624`. E evidence `155a72b69589649b907621f4e1c70065ffc4adc4`. Start `52ba22fa5634f3222da8dc44bda51ee1c8fa795e`, unchanged app `59416aaae3698016f091f27eed3331a9f0b9e12b`. Resolve the final log-only commit from main or descendants with `git rev-list --first-parent --reverse 87fde572aac40f81defd50e4dd67b918d00fb624..HEAD | head -1`.

- EC stock cancelled at pressure 2. Immediate fresh Gemma entry passed. Ordinary turn and four-message reopen passed. No worker payload.
- First EM comparison check blocked without constructing. User-requested recheck passed. EM completed once at 512/128 on both roles, with verified consumption and five-message reopen. Public synthesis reversed a $7 surplus and omitted totals. Qualification failed. Do not replace either observation.
- GT three threads each matched the six-thread reference on long prefill, all five answers and six teacher positions. No consistent improvement. Deferred recovery replay passed even with a second denial. A live request after a failed restore remains unverified.
- Final selection unchanged 512/256, six/six, Q8_0 K/V, G4096 and Q2048, original sampling, limits and B policy. Zero deployed savings. No joint context expansion, alternate placement, additional Qwen thread trial or concurrent work. [Matrix](step7s8e/experiment-matrix.json) and [verification](step7s8e/verification.txt) include all outcomes. H01, T05, J04 and other earlier issues remain open.
- All E work complete. No interrupted observers, pending load, retry, active owner, lease, diagnostic server, scheduler or temporary code change. No production changes and no push. Both private exports restored. Preserve unrelated work exactly as below. The only historical document edited was the roadmap in A. D skipped by user.
- Next executable action for inspection only is `.venv/bin/python -B docs/step7s8e/report.py B GI EC EM GT G0` at repository root, then the [offline checks](step7s8e/README.md#offline-checks). No more E runs. If separately authorized for F, begin with the handoff's offline paired-admission review. No F work started.

## Historical notes · E0 checkpoint before experiments

The final state above supersedes all historical next actions below.

Start and latest before logging `52ba22fa5634f3222da8dc44bda51ee1c8fa795e` on main. C handoff `3298dd682197b186c49645c742d0a42371a176e3`, evidence `dbf4bf07ab034c025e725cb94f2189080659b819`. Application `59416aaae3698016f091f27eed3331a9f0b9e12b`. Resolve current HEAD and latest E checkpoint with `git rev-parse HEAD HEAD:app` and `git log -1 --format=%H -- docs/STEP7S8E_RESTART.md`. Last dated entries below supersede earlier actions. User brief c0d54114-556b-43b6-93c0-5b07fb59bef4. 7S8D SKIPPED BY USER. Local only, single session, stop after E.

Scope verified. Preserve all eight working paths and the index including staged popup.py and index.html. Preserve untracked 6329 and ignored 34 entries, all 202 asset checks, models, store, credentials, character, conversation, identity, UI and website. Compare `git diff --cached --binary | shasum` 8e4cc9d7d06cbed40db1977a21eab592d01f0038 and `git diff --binary | shasum` cc4e9a1ff5bcf863bf7ac5b46acb8d3afd43d8c6. Excluding E docs, `git ls-files --others --exclude-standard -z` SHA1 5d71648301ce36efe4e25356736c361800581d5c. `git ls-files --others --ignored --exclude-standard --directory` SHA1 ec1a31b4ae5632b7ad25645f1193fb110df09721. Verify H/assets and H/mouth with shasum -c. No existing E records, active diagnostic process, listener or model holder at start.

[Exact matrix](step7s8e/experiment-matrix.json) and [B guard settings](step7s8b/policy-before.json) govern these trials. Production unchanged, no temporary patches yet. Current choice 512/256, six/six, original contexts and Q8_0. C's smaller graphs and fixed-suffix fidelity survive, GI failed, no recovery request followed. No attribution to microbatch. Prior registers and pressure risk open. [Progress](STEP7S8E_PROGRESS.md) and docs/step7s8e/ID.jsonl are the decision and raw records. No E trial started.

Next E1 inventory and deterministic gates, prepare disposable exports, then review EC and EM before optional GT. A normal initial pool of at least 11000 MiB is a comparison screen to avoid repeating GI's low-headroom regime. Actual admission and monitors always use existing policy. No change to production thresholds. Require the full automatic journey and cleanup, compare actual headroom and performance before deciding. A material slowdown (roughly 10% or worse on matched public or sustained measures) needs stronger evidence. No retention solely for smaller graph reports.

From repository root in zsh

```sh
export R="$PWD" py="$PWD/.venv/bin/python" T=/private/tmp/akane8e.5deSKof8 H=/private/tmp/akane6h.qaNv2UoZ D="$PWD/docs/step7s8e" A=/private/tmp/akane8a.N5aBeWJo
mkdir "$T/tracked"
git archive 52ba22f app tests scripts docs pyproject.toml | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
sh "$H/over.sh" maintained
```

On interruption inspect latest records, ledger last events, `ps -axo pid,rss,comm`, `lsof -nP -iTCP -sTCP:LISTEN` and `lsof -t` on each model. Require empty outputs with exit 1 on file probes. Confirm drained scheduler, released owners and no leases. Any missing terminal record means interrupted until investigated. Preserve evidence. Never overwrite an ID or repeat completed work. Use a fresh mktemp directory only if T is missing. See [A](step7s8a/README.md) for equivalent overlay. No push.

## E1 complete · E3 control next

Checkpoint ec0a486. [Inventory](step7s8e/inventory.json) from `PYTHONPATH=. "$py" -B "$D/inventory.py"`. No alternative placement trial. Metal already carries all layers, attention and state, no evidence of CPU compute limiting these paths. One GT diagnostic with three threads of each kind to test possible host scheduling overhead at half the performance core count. Strict extra 512 MiB at entry and again as remaining allowance after weights for GT only. Derived 8192/2048, 4096/4096 and both lose qualified defaults, turn off thinking and reduce execution to 75 s. No settings change.

Created T/tracked and T/maintained as above. Both app/tests/scripts identical to A exports before observer changes. Copied tracked to T/finalist and applied C diagnostic-only.patch with patch -p1 there only. App hashes match GI. Deterministic gates passed with original listener. Now both tracked and finalist have B's journey.patch on the observer and test listener. No checkout production edits. See verification.txt. No active trial yet. EC then review before EM. Only run an unfinished approved ID once, from the matching export.

```sh
ID=EC  # tracked for EC or GT, finalist for EM
cd "$T/tracked"
PYTHONPATH="$R/docs/step7s8c" "$py" -B - "$ID" < "$D/run.py" > "$T/$ID.out" 2> "$T/$ID.err"
```

Exclusive ledger and synthetic-ID profile. Inspect effective, guards, stopped generations, authorized, ack_persisted, result, delivery, durable, drained, reopened, no_holders, complete. Observer completion alone does not qualify a candidate. No private responses or paths in committed logs. Review actual worker entrance separately from starting pool. E2/E4–E7 pending.

EC · IN PROGRESS. Exclusive EC.jsonl. No production change. · 2026-12-20T00:25:41.061991+00:00 · 97cf251ffe

EC · construction 1 L1 4096 512/256 threads 6/6 started. No retry. · 2026-12-20T00:25:45.973883+00:00 · 97cf251ffe

EC · construction 1 L1 4096 512/256 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:25:48.336985+00:00 · 97cf251ffe

EC · construction 2 L2 2048 512/256 threads 6/6 started. No retry. · 2026-12-20T00:25:53.123767+00:00 · 97cf251ffe

EC · construction 2 L2 2048 512/256 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:25:55.850465+00:00 · 97cf251ffe

EC · construction 3 L1 4096 512/256 threads 6/6 started. No retry. · 2026-12-20T00:25:57.135824+00:00 · 97cf251ffe

EC · construction 3 L1 4096 512/256 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:25:59.356816+00:00 · 97cf251ffe

EC · Observer ended. 3 constructions, denied=True, no holders. Review before selection. · 2026-12-20T00:26:07.825063+00:00 · 97cf251ffe

## EC qualification failed · E4 next

EC at 97cf251, observer exit 0. Real 512/256 worker pressure 2 at t=16.182, cancelled at first draw, zero credited private or final positions and no result. Foreground release verified, worker closed at 16.845, fresh L1 entry passed at 16.998 after pressure returned to 1. Restored and answered Sheldon, four messages cold reopened with zero pending. Scheduler stopped and no holders. No retry. Preserve EC alongside successful B and failed GI. No change to production. End pool about 10095 MiB, below the 11000 initial comparison screen. Do not force another trial.

Next E4 deterministic replay including a second pressure denial at retry maturity. Then use a single no-load comparison gate for EM after independent offline work. Require natural recovery, two normal readings above screen with strict paging checks, no holders and unchanged admission. If ineligible record blocked before construction. Do not repeatedly poll for a favorable start. GT remains pending review. If EM eligible, use the B journey on T/finalist, compare with successful B for completion and with EC for matched stages. An interrupted control cannot establish the effect of microbatch size on completion latency.

## E4 replay complete · E3 host check next

T/tracked with AKANE_NEXT_L2_CONCURRENT=false PYTHONPATH=.:tests "$py" -B -m pytest -q -p no:cacheprovider "$D/test_recovery.py" passed. Real application and scheduler with fixture models and C readings. Early request blocked even with recovered reading, pressure still blocked a due request, next fresh admission at new deadline succeeded. Exact two turns, separate IDs, no resurrected findings after reopen. No live post-denial retry attempted. No defect demonstrated. A references rechecked. Production unchanged, no live run.

From root run `PYTHONPATH=. "$py" -B "$D/check_start.py"` once. Inspect preflight.json. This no-load screen is in addition to the E runner's own preflight. A failed screen blocks EM. A successful screen permits one EM attempt with the same settings as originally planned. No rerun of EC. Do not patch the checkout.

## EM first comparison check blocked · explicit user recheck

At ef5b9ac preflight.json recorded no holders, normal pressure, flat paging and 10827.70 then 10551.77 MiB. Both below the advance 11000 MiB screen, so no model launch. Preserved. User then requested “try again”. Perform one new check with `PYTHONPATH=. "$py" -B "$D/check_start.py" --user-recheck` in recheck.json. No change to comparison bar or actual policy. Only if eligible proceed to the single EM journey in T/finalist. No repeat of the failed EC control or of GI, no previous EM loads. No production change.

Requested recheck eligible. Both pools over 12500 MiB, 71%, pressure 1, no paging growth and both holders clear. Next EM once in T/finalist with its own repeat preflight, original contexts, Q8_0, actual 512/128 selector, native six threads each and unchanged policy. Preserve failures and cleanup. No production changes.

EM · IN PROGRESS. Exclusive EM.jsonl. No production change. · 2026-12-20T00:28:10.426524+00:00 · 091bc6efc2

EM · construction 1 L1 4096 512/128 threads 6/6 started. No retry. · 2026-12-20T00:28:15.306306+00:00 · 091bc6efc2

EM · construction 1 L1 4096 512/128 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:28:16.393049+00:00 · 091bc6efc2

EM · construction 2 L2 2048 512/128 threads 6/6 started. No retry. · 2026-12-20T00:28:20.377531+00:00 · 091bc6efc2

EM · construction 2 L2 2048 512/128 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:28:23.078221+00:00 · 091bc6efc2

EM · construction 3 L1 4096 512/128 threads 6/6 started. No retry. · 2026-12-20T00:29:20.028635+00:00 · 091bc6efc2

EM · construction 3 L1 4096 512/128 threads 6/6 verified. Work and cleanup pending. · 2026-12-20T00:29:22.312488+00:00 · 091bc6efc2

EM · Observer ended. 3 constructions, denied=False, no holders. Review before selection. · 2026-12-20T00:29:32.664560+00:00 · 091bc6efc2

## E3 EM resource journey complete · qualification failed

091bc6e EM, exit 0, three verified 512/128 owners. Protected G6 B admission, acknowledgment, 1023 private plus boundary, 97 final, verified release and restoration, one commit and consumption, Moss follow-up and exact five-message reopen. No leaked owners, queues or holders. Qwen returned the B finding, Pine at $93 with $7 left. Gemma publicly reversed the margin to $7 over budget and omitted both other totals. Synthesis input differs from B. No causal inference. **Reject integration. Keep 512/256.** No checkout application changes to revert, diagnostic patch only in T/finalist. No further Qwen or journey trial.

Next E2 GT, one Gemma-only 3/3 screen against C G0 with full 512/256 and extra 512 MiB entry and post-weight protection. Use T/tracked and ID=GT with the existing E runner command. No further screen if rejected. A thread comparison is independent of EM. E5 to E7 and final docs pending.

E3 evidence verified. Corrected offline MemoryReading keyword call without changing any trial or expected outcome. Nine E tests passed. Proceed to GT. No active native processes from EC or EM.

GT · IN PROGRESS. Exclusive GT.jsonl. No production change. · 2026-12-20T00:30:10.678159+00:00 · d2c9a71d3e

GT · construction 1 L1 4096 512/256 threads 3/3 started. No retry. · 2026-12-20T00:30:15.102459+00:00 · d2c9a71d3e

GT · construction 1 L1 4096 512/256 threads 3/3 verified. Work and cleanup pending. · 2026-12-20T00:30:16.231991+00:00 · d2c9a71d3e

GT · Observer ended. 1 constructions, denied=False, no holders. Review before selection. · 2026-12-20T00:30:28.877863+00:00 · d2c9a71d3e

## E2, E5, E6 complete · no further inference

At d2c9a71 GT verified 3/3, full offload and original graph dimensions. Same five answers, 796 warm positions, 0 across sessions, all six suffix sites unchanged. Long prefill 927.50 vs 927.36 on G0, first public delta 2.193 s on both. No consistent benefit. No Qwen thread sweep. Released, no holders. No change to six threads. E5 retains Qwen 2048 and Gemma 4096 because expansion would lose qualified settings. No qualified savings to spend. No new combined mode. E6 retains all shipping settings. No production changes. E7 pending final ledger checks and handoff. Scope now includes only the roadmap section of A in addition to the E deliverables. Next check all E cases offline from root with PYTHONPATH=.:tests "$py" -B -m pytest -q -p no:cacheprovider "$D" and read "$py" -B "$D/report.py" B GI EC EM GT G0. Check final lsof, listeners, staged, working, untracked, ignored and asset checks. No retry.

## E7 verified · handoff next

All ten E and thirteen C evidence tests passed separately. Both file probes returned 1 and empty output. No remaining diagnostic listener or native process, owners, leases or scheduler. Reversed only the temporary candidate and observer patches under T. Verified restored exports against A. No temporary code modifications remain. Synthetic profiles and diagnostic text in T are private scratch. All readings and outcomes preserved in docs/step7s8e. No further runs. Complete README, evidence commit, handoff and log closure, then stop at E.
