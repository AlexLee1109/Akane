# 7S7D-C — PASS WITH LIMITATIONS

Completed directly, without subagents. Both [original](step7s7dc/ORIGINAL_REQUEST.md) and [continuation](step7s7dc/CONTINUATION_REQUEST.md) apply. See [handoff](STEP7S7DC_L1_ARCHITECTURE_REWORK_HANDOFF.md), [implementation plan](step7s7dc/IMPLEMENTATION_PLAN.md), [decisions](step7s7dc/DECISIONS.md) and [verification](step7s7dc/VERIFICATION.md). Historical next steps below are superseded.

* Starting main d1c37a8550b43b6ed1f94c1091bbd9ba1bdf39ed, app 421bb23636b4c0705846721b4405ff8532f25575. Production change 00d71b4da798fb92d6159445eb3a9fedb236e5eb, app 0967b1cb480fb9a6b642adc66fb125a4e024e9e7. Pre-closure HEAD 5425270ab9bf6803144e24fd2e0e6674bd31d6de. The documentation closure is the commit containing this update, available via git log -1 --format=%H -- docs/STEP7S7DC_RESTART.md. Verify current git rev-parse HEAD HEAD:app before resuming.
* Full C1–6 and supplement complete. Current RC is the strongest qualified implementation. Greedy grammar routes independently of speech sampling. The approved native cut discards temporary wire conditioning, speech uses its own sampler with fitted prior opening, and Gemma determines what to say. B handles authoritative state, custom identity and unsupported runtimes. Rejected follow-ups and reasons below. Do not apply an experimental patch on top of production.
* No experiment pending or active. No E. No push with unrelated prior unpublished history. If verification needs repeating, first run cd docs/step7s7dc then ../../.venv/bin/python -B results.py | diff -u results.json - and ../../.venv/bin/python -B reconcile.py | diff -u reconcile.txt -. Native replays require the isolated exports and recorded Metal configuration in VERIFICATION.md. Never reuse an output path or user store. Revert only 00d71b4 on a clean branch to roll back. Preserve all unrelated paths listed below.
* All release regressions passed on the app tree above. Meaningful but limited gains in matched singles and trajectories, fewer missed explicit requests and lower latency. No material new protected contract failure observed. Errors include the fraction, unsupported emotional assumptions, first-person recall errors, public commentary on retrieved history, weak continuity and patchy humor. One evaluator, synthetic tasks, sequential worker and transport timing only. No independent human preference claim.

## Recovery history in chronological order

Rework L1 for grounded, expressive conversation and reliable coordination. Binding instructions in step7s7dc/ORIGINAL_REQUEST.md, and step7s7dc/CONTINUATION_REQUEST.md. Work directly, no agents, training, scripted judgment, extra mandatory passes, unrelated changes or E.
Starting main d1c37a8550b43b6ed1f94c1091bbd9ba1bdf39ed, app 421bb23636b4c0705846721b4405ff8532f25575 also at 698cbc0. For subsequent documentation commits use git rev-parse HEAD HEAD:app. Preserve all initial changes (git status --short outside D-C, including website deletions, CA deletions, popup, pyproject, ignores, tests, local settings, B2 ongoing.patch/ongoing_check.py). Never reset. Baseline B2 production with adaptive selection and mode-first Gemma, no B2 experimental changes. No D-C adoption, rejection, tests or active native runs yet.
Next read B2 restart and verification, trace effective frames and implement isolated candidates. Use .venv/bin/python on local Metal Gemma 4096/256, existing Qwen and Kokoro configuration. Evidence, commands, decisions and ledger under docs/step7s7dc. Pending C1–6 per IMPLEMENTATION_PLAN.md. Unknown blockers. Roll back experiments by discarding isolated exports only. Require reproducible matched conversational gain, operational safety, protected regressions, integrated native and runtime evidence for production. Update this file and PROGRESS.md together at each milestone. Latest entry supersedes earlier state.

C1 verified B2 trace, binding and current execution path. mac_memory requires counters outside sandbox, pressure 1 available 14.35 GB before launch. Next run base-gate through a guarded export with synthetic profile replacement between cases, then compare native decision architectures. No changes to app.

C2 baseline completed and released (base-gate.jsonl, 20/20 completed, 19/20 expected routes, private request went to D, three unsupported confirmations/promises and false motel memory). Exclude excluded-reset.jsonl as custom-store reset was refused, now using only brand-new /private/tmp/dc.*/live/data in guarded exports. Duet greedy route + fresh public sampler on one sequence, 42 checks pass. Running duet-gate. Inspect outcomes before social trials.

Duet released, rejected. Missed all three explicit shop requests including frozen and live history, also got 27 for two thirds of 81. Next binary-route uses semantic yes/no tokens on a disposable question, still greedy and no planning. Must isolate grammar choice from fallback paths before any adoption.

Binary released, rejected on frozen, live and standalone shop plus public process text on standalone. Verbs and Authority running on route (same matched situations as gate). Verbs tests action names and Authority restores explicit R/D system policy. Check release and correct D first.

Verbs and Authority each delegated all 3 explicit tasks but failed completion on the constraint problem and leaked a decision label (Verbs on complex, Authority on private). Reject. Next Echo keeps symbols entirely in the temporary suffix, primes speech penalties with only the previous fitted assistant turn to reduce copying. Compare Focus without priming if eligible.

Echo-route 7/9. All three explicit and complex reached D, but plaque and private also D. Reject. 42 existing plus 13 simulated boundary checks passed. Baseline ground 24 completed, incorrect crown, roster, jam ownership, missed button comparison. Pressure baseline in series. Next compare only native branch choices on frozen Gemma frames using probe.py, no dispatch. Full application confirmation required.

Pressure baseline 4/4 completed, Lark and vault correct. Probe released. Action and Task 19/19 expected choices on fixed dialogue, Natural missed complex, Echo extra D. Select Action because it preserves wire IDs and fallback. Running action-gate and action-ground serially. Next inspect complete speech and grounding then check transfers. No production changes.

af2fc33 app still 421bb23. Action gate released, 20/20 expected routes including 3/3 explicit, 5/5 action declines, no private answer, 6/6 arithmetic/technical probes. Motel fiction-as-memory persists. Action ground in progress. Next inspect grounding, run pressure, speech and integrated checks for any eligible finalist.

Action ground completed 24/24 with correct routes including the button job. Credited jam and listed ship, but claimed to record the jam and promised a badge record update without an editor action. Reject unrestricted Action for these memory claims. Transfer, matched baseline and small development social screen in flight for diagnosis. Next keep approved-memory contexts on the qualified path and inspect whether attribution survives after recall drops.

Action-transfer released 15/15 routes, including both explicit at 947 versus 0/2 for B, reminder correctly declined but invented a prior Hamlet statement. Select and Close prepared with qualified profile and memory boundary. Next Close gate and transfer before fresh qualification. Active development Action-social on mail, duel, talk.

Action social completed all 15. Story participation and a library idea, but overtly celestial and distant quiet company. No adoption. Running Close gate, transfer and paired base-social. Eight patch screens archived in architecture.txt.

Close rejected on 320 frozen private probe, lengthy process response hit limit despite normal delegation. Close transfer and base social running. Next Current reduces penalty priming to the opening 12 tokens of the previous answer to discourage repeated starts without penalizing entire ideas. Unprimed is its ablation. Final new panels and ratings rubric frozen in IMPLEMENTATION_PLAN.md and panels.py.

Close transfer 14/15 (missed easy). Base social complete. Running current-gate current-transfer base-repeatgate. No pending adoption. Compare 947 on fixed histories and inspect private probes before final panels.

Current 20/20 gate and 15/15 transfer, all expected routes, including 5 explicit. Refused Hamlet memory, motel still invented. RC hardens unsupported capability guard and diagnostics without changing rendered text. 42+13+3 checks passed. Early fake context used a missing object rather than an incompatible owner and thus failed before sampler init, now tests distinct real-looking owners. Byte-count fake requires 8192 to fit B, native still 4096. Base repeatgate running, next currentrc-repeatgate, ground and pressure, development comparison.

Independent repeatgate at 947: baseline 11/12 routes, 11 completed, constraint calculation hit limit. Current RC 12/12 routes and completed, missed fraction (27 vs 54). Treat that as real accuracy cost. Ground/pressure/social running serially. Next compare real D authorization, execution and speech if grounding and development hold.

c2c9b46 app unchanged. Current RC ground released, all 24 completed and expected routes. 9/9 selected recall frames equal B. Jam attribution after quote disappears improved, badge promise absent, crown partial. 42+13+4 checks pass including one generator, independent sampler and model-only penalty history. Next complete pressure and social comparisons then guarded Qwen/Kokoro.

Pressure released 4/4. Selection same. Strict correct 2→3/4, improved Atlas ownership, cactus mentions socks but adds ungrounded details. Next inspect social. If no operational failure run real protected integration and frozen panels.

Current RC development 15/15 local. Contributes lukewarm static and a title, more direct exit, one emoji and several celestial or device digressions. Next controlled printer, actual Qwen protected, failed executor, Kokoro and Unprimed ablation in series. Final panels frozen and unopened.

Controlled attempt excluded-observer.jsonl stopped before delivery sampling with ready status. In plain create_completion binding._seed is stale until first iteration (llama.py 1389). Moved verification for plain generation to actual sampler construction and retained early check on direct native generate. No production edits. Rerunning same series, separate exports. Check terminal state, counts, sampler seed and release.

Controlled printer corrected and released. Exact source, 3/3 totals and $5 margin, consumed and seven reopened entries with zero pending. Actual Qwen protected in progress followed by failure, speech, and ablation. Handoff draft in docs. Next audit protected delivery and run held comparisons.

Protected Qwen released. Exact verified request, 55.52s execution, validated totals and margin preserved, consumed, five entries reopened and zero pending. Pressure 1, +5.20 MiB pageouts, no swap growth. Failure, speech and ablation pending.

Injected executor failure reported FAILED without retry and reopened four entries, no pending. Kokoro 2/2 exact with PCM leading first word by 82.5 and 83.8 ms. Ablation in flight. Next profile-isolated sibling reproduction, then held singles and sessions in alternating arms.

Unprimed social 15/15, same three openings. More restrained quiet response, weaker premise continuation and abstract relativity lecture. Select currentrc for operational results and concise story/title, no claim that penalty priming alone explains quality. Frozen terminal queue running serially: base-retrieval currentrc-retrieval base-singles currentrc-singles currentrc-sessions base-sessions currentrc-repeats base-repeats base-returns currentrc-returns. Inspect masked pairs before rating, then production decision, regression and handoff. No rerun of completed outputs.

Retrieved sibling comparison 4/4 expected routes on both arms, 6/6 same hashes including two acknowledgments. Frozen singles and trajectories running. Remaining regression script regress.sh requires new scratch path after adoption decision.

d89bb66 captures integrated evidence, app remains 421bb23. Held panels still running. Reproduction: from docs/step7s7dc use ../../.venv/bin/python -B review.py currentrc singles, then remaining panels. Record *.marks before unmasking with summarize.py currentrc.

Masked 2137 singles rated before unmasking. 4.369 → 5.119, 9/12 wins, 5 → 1 terminal questions. The candidate mishandled the empty room disclosure and made unverified claims. Held trajectories and repeats pending. No tuning.

2137 sessions masked ratings 4.625 → 5.458, 5/6 wins. All 24 turns local and complete per arm, 8→1 terminal questions, 877→476 words. New bus sign-off miss and budget advice, radio control marker in baseline only. Await 3511 six singles, three sessions and seed audit before adoption.

3511 masked six singles 4.783 → 5.389, 4/6 wins. No opinion prompt on this subset. Waiting for returns and audit. First seed and repeat operational controls have no unresolved hard failures on RC so far.

Masked repeats at 3511 scored 4.783 → 5.389 on six singles and 5.583 → 6.833 on three conversations. All nine repeat openings matched their respective original arm. Continuity tied on repeat sessions, including a lost cover credit. No new transport, routing or completion failure there. Promote Current RC for full release checks. The checkout requests concurrent L2 and a 144 s timeout with TTS off. Verify admission on that policy without overlapping model loads.

Production candidate committed 00d71b4da798fb92d6159445eb3a9fedb236e5eb, app 0967b1cb480fb9a6b642adc66fb125a4e024e9e7. All three files are byte-identical to currentrc.patch applied on d1c37a8. New tests plus adaptive generation and marker leakage passed 15 with 165 subtests. Release pending localgate and full regressions. Revert only 00d71b4 in a clean checkout to restore baseline.

production-localgate completed and released with concurrent admission enabled, TTS disabled and Qwen unloaded. All 35 answers, 35 routes and 41 prompt hashes including acknowledgments matched Current and 35/35 routes met expectation. Running base-feedback and production-feedback to test newly generated cross-session history. Next regress.sh /private/tmp/dc-checks-00d71b4.

Feedback 4/4 expected routes each and 2/2 album title attribution each but the cover exchange was absent in every recall frame. At 2137 production emitted unwanted process commentary on the retrieved prior answer. No hidden state or private channel involved, still an important public quality failure. Run reciprocal history crossover before release to verify whether preexisting evidence path reproduces under identical input.

Crossover completed. With each prior transcript held fixed, both builds produced the same 12 frames and eight answers, including the undesirable self-description. Retrieval selected only the title exchange. Treat as history-sensitive quality risk in unchanged B, no private data, hidden channel or protocol output. Full tracked/maintained export matrix running on 00d71b4 at /private/tmp/dc-checks-00d71b4.

Tracked export passed 413 with eight deferred, CLI 147 and Node 20. Maintained export and guarded vocabulary still running or pending in the same regression process. Recovery logs in suite.txt and /private/tmp/dc-checks-00d71b4.

Supplement saved in step7s7dc/CONTINUATION_REQUEST.md. HEAD 00d71b4, app 0967b1cb480fb9a6b642adc66fb125a4e024e9e7, clean app, original unrelated changes retained. Qualification passed tracked/maintained 413/1159 with eight deferred plus one maintained reservation all covered by V1 9/9, CLI 147/801, Node 20 each, focused 54, transport 4, cancellation 43. Still IN PROGRESS. Confirmed 35/35, 12/12 repeat, 947 fraction 27, jam credit and story participation. Motel request explicitly says pretend. Public wording lacks a frame, test recovery. Running production-technical base-technical production-origin base-origin. Next isolate exact fraction and jam, then investigate voice without redesigning the route.

Technical 17/20 B and 18/20 production. Same routes on 11/11 identical operational prompts across 320 and 947, plus live D after two different openings. Origin completed on both, both denied real events in 2/2 exits and recalled the two drinks after a detour. At 947 both misattributed jam on the initial evidence-bearing frame and maintained that error. Production fully labeled the cafe chronology. Current series production-isolate through lean-isolate, then ownership and route screening.

Isolate trials complete. Production, Bare, Heritage and Nonpolicy 1/4 fraction, Steady 0/4, Lean 3/4, Retained 4/4 but format 0/4. Ownership across four seeds flips to Akane 4/4 after My, zero after Your. Unsubstantiated memory-source language on frozen control. Next read lean-route, heritage-route and cadence-social. Production stays 00d71b4. Use results.py --interim while series runs.

5425270 protects D-C adoption evidence. Lean and Heritage both got 9/9 routes under different identity framing. Misleading exception in Lean and unwanted public process text in Heritage. Cadence had a better mail continuation and short quiet acknowledgment but residual device talk and deflected initiative. Front moves avatar below character. Running front-route, lean-social and both handover screens, then fresh shorts/longer in new_panels.py. No change to production.

Front and Lean rejected on public wording and competence. New handover B 5/6 vs production 6/6, explicit tile comparison delegated only in production after creative naming. Check fresh 4153 panels base-shorts production-shorts production-longer base-longer with review.py production, save marks before unmasking. No further adjustments on held scripts.

Masked 4153 fresh singles complete 8/8 each, my ratings 4.323 → 5.941 with 7/8 wins, words 258 → 146. Unsupported details on a walk. All six full regression logs match original digests. Await completion of both longer panels, then score before unmasking, audit, close with limitations if qualified.

PASS WITH LIMITATIONS. All native runs released. At 4153 four fresh scripts 3.959 → 5.193, all 16 turns complete per arm. Prior answers present at each live follow-up. Missing tea room name and unsupported feeling watched remain. Final summaries, digests, patch reconciliation and exact copies of both requests verified. No outstanding qualification runs, no experiments in progress. Keep production 00d71b4. No push or E.
