# 7S5G.6 progress · December 15, 2026

## Start

Main 5aa091bce841f1b647c6980c10e4942ee0747983 +13, empty index. Nine unrelated files (conversation/native, companion adapter/server, UI assets/popup and four static assets), 501 insertions and 139 deletions, diff SHA-1 d86001b745f11e72ed2bc017ac50960426892acf. 6,331 untracked. Read retained handoffs A.1 through G.5 and D through G.5 progress in docs, issue register and incomplete A draft at /private/tmp/akane-7s5a/handoff-draft.md. No completed A handoff. Use clean tracked export. Initial focused run overlapped GGUF hashing, five holder refusals, 649 passed. No inference attempted. Recheck sequentially after shasum exits. Next freeze native plan.

## Architecture traced

Companion server → next_adapter.reserve/run_turn → ConversationHost.stream and ContextAssembler → InteractionModel and Gemma template → native spoken choice or direct stream. Host authorizes exact current text, reserves scheduler job, streams isolated acknowledgment, commits matched user pair then publishes. Independent scheduler takes lazy lease. Adapter sequential handoff closes and checks Gemma before guarded Qwen load. NativeBackgroundExecutor revalidates and fits context. NativeModel bounds private sampling then switches to structured completion. DetachedExecutor validates origin and source subset. Scheduler and adapter release Qwen and attempt guarded restoration. Inspect actual archival ordering in traces. Ready loop pins the result, host builds latest-quote continuation, buffers public output, validates, locks commit and consumes. JSONContinuityStore and task_findings own durable evidence. Conversation resumes through reserve. Manual selection has separate scope and validation. No new path proposed. Next compare actual native transitions to this trace.

## Frozen plan before sampling

Scripts/native_step7s5g6.py (lowercase scripts, initial SHA256 cf14ab61e2e29ac29699fad476f0d46bece5c1192b824b9ac81bb7b6235198b9) defines exact requests. Clean source 5aa091b. Isolated roots, local profile 75b678e2-884d-5898-b57b-78a82b538416, popup b34dca53-8d32-5dad-812e-cdd9882bd4ac, prices 68bfe118-e15b-560e-98ec-89b7d59fd94a, unrelated b9bd5fa2-6732-5085-aff8-f85a17d4f67f. Check actual incarnation, exact digest, user source, persisted pair and approved state.
- A five R via loopback, watercolor, user's moss green, recall, extension and navy correction. No claimed save, zero jobs.
- B free D, exact seat request. Cedar $72 fails 14, Pine $93 wins with $7 left, Oak $103 exceeds cap. One acknowledgment, one Qwen structured finding, one Gemma continuation and consumption. Ordinary tortoise turn afterward. Cold restart B, recall and ordinary scarf both R. Off process reopens B, direct comparison $18 vs $20, synonym and manual queued cancellation.
- C free D, prices in different session. Require $85 approval, $5 each and $8 once, old $58 finding distinct from $60 public error. Exclude umbrella. New quantity 16, worker $88 over by $3. While queued, real current-turn correction to $90 only, R. Require synthesis $88 with $2 left, preserve original approval and archive. Prior and latest evidence inspected separately. Same delivery and follow-up requirements as B.
- Active cancellation free D on rides, cancel after at least 12 native reasoning positions, zero finding and continuation, verify status and ordinary R after restoration and reopen. Only if a routing miss prevents needed downstream evidence use one separately labeled controlled initial decision per missing path. No silently replaced cases.
- G.5 dev ink, save, reject, walk, van, queued, ready, cancelled and held mail. Same keys as G.5. No tuning. G.3 two reopened cases and all B/D/F rows, protected state tests and deterministic injected pressure transition.
- Confirmed independent auto async lazy local on, concurrent false only in process, Gemma 4096 off 256/64/384, Qwen 2048 on 1024/256 and 72/120s. Seeds 320/84121. 0.3.38 Metal. SHA256 Gemma df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3 and Qwen 03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8. Usual 5632/7680 MiB estimates plus 1536 reserve. Check holders, process RSS and two readings, cold policy per batch. Stop on admission denial, unsafe pressure, stale ownership or integrity failure. No forced pressure. Never collect private output.
- Maintained 654 focused +355, 991 +464 full, clean 246 +215 with seven skips then 253 +215 linked, Node 16 both. Next A. Run from clean export with `PYTHONPATH=tests "$py" -m scripts.native_step7s5g6 "$tmp/A" A`. Each mode writes one incremental event log and temporary synthetic input files.

## Native preflight and retrieval

A passed holder and policy checks, 11,563,728,896 → 11,736,842,240 VM pool bytes, pressure 1, swap 382.31 MiB, pageouts 3852.375 MiB. Further preflight events and cleanup are the first and last resource rows of each ledger. 134/134 retained rows equal G.5 finalb/d/f except *_ms. G.3 9 tests, synthesis inputs 1540/1533, four decisive spans once each. Next read A's committed and reopened turn pairs then B.

## A and B

[A](step7s5g6/A.jsonl) 5/5 free R over actual loopback streams matched store and state endpoint, moss green attributed correctly, navy applied, no memory change, 5 pairs on reopen. [B](step7s5g6/B.jsonl) free D and exact authorization. 11,032,674,304 bytes at entry. Gemma parked. Guard log “Background inference stopped by native memory guard: Unsafe macOS memory pressure level 2 for this inference phase.” During Qwen load before first sampling. Cause native_resource_guard, l2_resources, no result, archived receipt, consumption or pending work. Automatic Gemma restoration succeeded. Ordinary Sheldon reply and HTTP state matched. Reopened two pairs. Zero holders and active jobs. Preserve B as failed delivery. No immediate retry. Test-only injected pressure during active fake worker also passed in clean export, including denied restoration, later safe retry and store reopen. Next Gemma-only behavioral checks and reassess conditions for C.

## Behavioral and deterministic recovery checks

`"$py" -m scripts.evaluate_step7s5g5 "$tmp/dev" dev --only ink save reject walk van queued ready cancelled` and `"$py" -m scripts.evaluate_step7s5g5 "$tmp/held" held --only mail` in clean export. 9/9 normal stops, no changes to approved state during speech. [Dev](step7s5g6/dev.jsonl) reproduced false ink save at revision zero, walk ownership error and conflicting van statements. Actual editor save and approval refusal correct. Queued, ready and cancelled facts 3/3. [Mail](step7s5g6/held.jsonl) offered unavailable sending. No new optimization. Before C four quiet additional readings 11.40–11.52 GB, pressure 1 and stable swap/pageouts. Distinct C request next. [Production inventory](step7s5g6/inventory.md) recorded from the retained export.

## C authorization

Gemma freely delegated at 1,155 input, recognized $90 in a real queued correction at 1,221, then released dispatch. Actual worker fit 452 + 1,024 + 256, all five optional sources including prior $58 and $60 and the price outside recent chat, no umbrella. Wait for outcome. Because B did not deliver, add a Brook-specific cold follow-up to restart mode on a C root. Ask what was concluded for 16 with the corrected budget, plus the unchanged scarf turn. No change to initial requests. Only use a separate supplemental B if conditions materially improve.

## C real resource cancellation and reopen

[C](step7s5g6/C.jsonl) pressure level 2 hit active Qwen. “Background inference stopped by native memory guard: Unsafe macOS memory pressure level 2 for this inference phase.” 717 private, zero final, native cancelled at 38.7213 s. Resource cause recorded. Qwen closed, Gemma restored, “Shelly” completed. 3 pairs, no finding or delivery on reopen, unchanged source digest and single $85 approval revision 1. No actual synthesis in either primary run. No unsafe retries. Next off on original B, final suites and recheck for materially improved conditions. If improved, prioritize the same C from scratch as one separately counted diagnostic for T05 and one independent early user cancellation. No substitute tasks.

## Explicit disable, restart and active cancellation

[Off](step7s5g6/off.jsonl) cold-reopened the B incarnation, two pairs, no active task. Direct $18 vs $20 and “Serene”, manual pending → cancelled, no Qwen. Process-local only. The harness initially expected deliberate mode even with routing disabled and then expected an enabled admission report. Corrected harness checks to match the disabled runtime. No production change.

[Cancel](step7s5g6/cancel.jsonl) free D after off. Existing cancellation API at 12 private positions, native cancelled after 0.039 s, zero final tokens, cause background_cancel, no archive or continuation. “The comparison stopped. It was cancelled after the work had already begun.” Then “Shelly”. Three pairs on reopen, no holders, leases or pending delivery. One active probe only. Four additional quiet VM readings 13.081, 12.839, 12.986 and 13.099 GB, all pressure 1, 382.31 swap and 3860.296875 pageouts in MiB. Material improvement over B and C. One separate repeat of unchanged C with the same correction to check the full path. Preserve 0/2 primary deliveries. Next inspect supplemental worker outcome, reopen if delivered and run final regressions.

## Supplemental delivery and cold restart

[Supplement](step7s5g6/supplement-C.jsonl) same free D, same $90 queued correction. Worker 452 / 1023 private / 54 final / stop. Valid $88 over $85 by $3. Gemma 1485 → 34 public, $88 against $90 with $2 left. One assistant-only continuation committed at revision 2 version 3, then “Tortie”. [Cold restart](step7s5g6/restart.jsonl) state matched 3/4 exactly. Recall R correct $88 and $2. Scarf R ended “Teal” but generated “Deep reasoning (D)” and confused scarf with prior tortoise. Normal stop, visible and stored. R04/B03 model presentation failure, no leaked native decision token or Qwen channel. Final 5/6, no rerun.

## Evidence and security

Checked hashes and reserves on all 28 native calls. 20 user replies matched streams. Confirmation of one archive, ordered five-source equality through validated finding, active approval ID, task digest, continuation pointer, approved state and no pending duplicates after reopen. C full synthesis contains one each of price, approval, correction, prior public, prior analysis and earlier question. Task text appears twice, as recent user history and explicit origin. No duplicated historical source. Withdrawal, stale identity and locked checks in 655 focused +355 subtests passed. Next finish maintained suites, register and handoff. No production edit justified.

## Regression and dispositions

Final focused 655 +355 subtests. Workspace 992 +464, Node 16/16. Clean 247 +215 with seven conditional vocabulary skips, linked 254 +215, Node 16/16. G.3 9/9, synthesis 1535/1534 with the same eight spans once and same 6/5 bound sources. 134 normalized B/D/F records matched both the pre-test export and G.5 directly, ignoring only *_ms. All 35 stable IDs reviewed in [issue register](STEP7S5_ISSUES.md), T05 open. Only a recovery test and observer script added outside docs. Next complete verdicts, commands and checkpoint.

## Handoff and stop

[Final handoff](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md) includes exact commands, timings, 38 independent findings and measured boundaries. [Summary](STEP7S5_SUMMARY.md) records prior denominators. Supplemental test-only overlay against unchanged tracked app passed 992 +464 after supplying missing scripts, fixtures and two historical inputs. No workspace-only material staged. Node replay of four actual state sequences passed. All new document links checked, all nine JSONL files parsed, 35 register IDs matched. Overall ISSUES, engineering and security pass on tested boundaries. Next verify the scoped checkpoint and stop. No 7S6 work authorized here.
