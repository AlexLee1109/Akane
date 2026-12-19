# 7S8C · COMPLETE

Objective — optimize native inference on the 18 GiB M3 Pro. Compare graph and cache reservations, allocation, prompt and decode speed, first token, authority-safe prefix use, numerical and conversational quality, useful expanded contexts and feasible private reasoning. Select per role only with evidence and qualify any adoption through real automatic protected handoff, durable reopening and regressions. Prepare D only. Single session. No push, concurrency, artificial pressure, other backend, data, avatar, UI, sampling, character or guard changes.

## Final state · COMPLETE

**PASS WITH LIMITATIONS for analysis. Production candidate BLOCKED.** [Handoff](STEP7S8C_RUNTIME_OPTIMIZATION_HANDOFF.md) commit `3298dd682197b186c49645c742d0a42371a176e3`. Final Git HEAD including the log-only closure resolves on this branch or descendants with `git rev-list --first-parent --reverse 3298dd682197b186c49645c742d0a42371a176e3..HEAD | head -1`. App remains `59416aaae3698016f091f27eed3331a9f0b9e12b`. No production changes and no push. All 7S8C acceptance and handoff tasks complete. No active run, held model, outstanding verification or retry.

| ID | Status | Disposition |
| --- | --- | --- |
| G0, Q0 | COMPLETE | Original 4096 and 2048, 512/256, Q8_0 selected |
| GA, GB, QA, QB | COMPLETE | Half-size graphs. B offered no extra savings. A failed subsequent integrated qualification |
| Q0, QA, QB longer diagnostic answers | FAILED | Final cap hit after shortened private screen. Preserved invalid responses |
| GF, GL, QF | COMPLETE | Keep Q8_0. QF longer diagnostic arithmetic FAILED despite valid JSON |
| QL | DEFERRED | Small projected benefit |
| Mixed both roles | BLOCKED | Metal combination unverified |
| GX | COMPLETE | More history, prefill cost and changed eligibility. Retain 4096 |
| QX | COMPLETE | Full B journey, larger fit, same-store reopen. Retain 2048 |
| GI | BLOCKED | Worker pressure cancellation and denied fresh restore. No payload. Verified shutdown and cold reopen. No retry |
| Qwen 8192 and longer live private | DEFERRED | Qualification and timing limits |

Production guards remain at B values. No memory savings deployed. H01, T05, J04, paired inference, sustained reliability and previous quality issues remain open. No further 7S8C work pending. **Stop here.** Next only if separately authorized is 7S8D Apple Neural Engine feasibility, starting with the read-only compatibility inventory in the handoff. No model conversion or ANE work in C.

## Chronological record

Earlier statuses and next actions below are historical. The final state above supersedes them.

NOT STARTED native experiments and production changes. No active model. First action inventory HEAD/app/worktree and A/B sources, inspect installed capabilities, write matrix. On interruption inspect this log, ledgers, processes, holders and leases. Do not repeat completed trials or retry for better results. Full local brief in attachment e1330ed9-bf94-4d8a-817a-a134057f0e57.

## Inventory COMPLETE

Starting and current HEAD c750363e39af895fcca094be1d880a9640a7e21e, B handoff 6423716f91d0426004199ef7f10469c893240b9f, B evidence 79d94fcb0c3b61ef265fa81c93cac646ffb0e083, app 59416aaae3698016f091f27eed3331a9f0b9e12b. git status -sb -uno main +34. Same two staged UI paths, eight working paths, 6329 untracked excluding C and 34 ignored. Staged/working diff and inventory shasums match STEP7S8A_PROGRESS.md. H/assets and H/mouth all 202 OK. Preserve all including private and ignored data. A/B handoffs and ledgers under docs/step7s8{a,b} are controls, calibration is in B handoff. H01, T05, J04 and 7S7 unresolved.

Commands at repository root with zsh. T is a new mktemp -d directory.

```sh
export R="$PWD" py="$PWD/.venv/bin/python" T=/private/tmp/akane8c.cNbtGwXR H=/private/tmp/akane6h.qaNv2UoZ D="$PWD/docs/step7s8c" A=/private/tmp/akane8a.N5aBeWJo
set -e
mkdir "$T/tracked"
git archive c750363 app tests scripts docs pyproject.toml | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
sh "$H/over.sh" maintained
"$py" -B - < docs/step7s8a/config.py > "$T/config.json"
cmp "$T/config.json" docs/step7s8a/config.json
```

Config matches A. Protected sequential only for tests, automatic async local independent lazy remains on, concurrent default untouched. Gemma 4 E4B IT QAT UD-Q4_K_XL 4096 thinking off seed 320, 256/64/384 reservations. Qwen3.5-9B Q4_K_M 2048 thinking on seed 84121, 1024 private including boundary, 256 final, 72/120 s. Both 512/256 Q8_0 K/V, six threads each, mmap Metal all layers flash KQV/op offload. Keep exact samples from B binding. B policy 5632/7680 + 1536, 512 included, 10%, cold and worker pressure 1 and swap/pageout growth 0/8, resident Gemma 1 or 2 and 32/32. Maintain fail-closed counters, holder probes, cancellation, leases, shutdown, release and fresh restore. No retries for favorable results. No quota assumed.

## C1/C2 COMPLETE · screening gates

Ran PYTHONPATH=. "$py" -B "$D/capabilities.py" > "$D/capabilities.json". Inspected installed binding, Metal symbols and A/B controls. Actual same-type support must be verified on each construction. Mixed Q8_0/Q4_0 BLOCKED for both roles. No positive mixed-kernel evidence, single-format Metal specializations only. Other speculative formats DEFERRED. Qualification is tied to both default contexts in app/config.py. Changing either size ordinarily changes thinking and deadline eligibility. Any expansion is diagnostic only and must preserve actual 1024/256, 72/120 on integrated work.

Fresh regression milestone COMPLETE. Before instrumentation compared both exports to A (app/tests/scripts, excluding caches). With AKANE_NEXT_L2_CONCURRENT=false ran "$py" -B -m pytest -q --collect-only tests in both exports, node --test tests/*.cjs from tracked, and "$py" -B -m pytest -q tests/test_native.py tests/test_lazy_duplex.py tests/test_independent_runtime.py tests/test_async_delegation.py tests/test_automatic_finding_delivery.py tests/test_step7s5g3.py tests/test_step7s6{c,d,e,f}.py from tracked. See verification.txt. Use step7s8a/README.md for maintained overlay if temporary H is unavailable.

Matrix in docs/step7s8c/experiment-matrix.json. NOT STARTED G0 GA GB and Q0 QA QB, then GF GL QF QL at the provisional compute pair, then GX and QX as independent gates. At most five screen constructions per role. Existing policy with extra MiB added to both the relevant cold estimate and remaining post-weight allowance (count once). A/B and L cut a dimension without assuming any physical savings, +512 exceeds each existing graph reservation. F16 potential increase about 105/30 MiB, +768 includes that and extra graph uncertainty. GX and QX +1024 cover projected attention increase 119/34, state and graph uncertainty. Reject changed placement, missing allocation proof, failed preflight or monitor stop. No pressure manufacturing or retry. Review each stage before proceeding. Q 8192, longer live reasoning and finalist adoption DEFERRED pending evidence. No active run or production changes. Next instrument disposable export. C3–11, artifact checks, verdicts, handoff and bounded D plan outstanding.

## C3 IN PROGRESS

Applied B observer to temporary tracked export only. Ran vocabulary fit (no weights). See fit.jsonl. Successful 203 targeted tests + 50 subtests, 17 frontend, collected 332 and 1070. No production changes. Next G0. Use the following commands, sequentially, once per reviewed ID. Run.py opens the ledger exclusively, records every admission attempt and construction start/end here, then terminal cleanup. Current HEAD resolves via git rev-parse HEAD. One private synthetic directory and stderr per trial under T. Never copy raw stderr or private reasoning to git.

```sh
cd "$T/tracked"
# Only during initial setup (already done)
patch -p1 < docs/step7s8b/journey.patch
PYTHONPATH="$D" "$py" -B - < "$D/fit.py" > "$T/fit.jsonl" 2> "$T/fit.err"
# Replace ID only for a new reviewed trial
ID=G0
PYTHONPATH="$D" "$py" -B - "$ID" < "$D/run.py" > "$T/$ID.out" 2> "$T/$ID.err"
```

Check git status -sb -uno, ledger tail, ps -axo pid,rss,comm, lsof -t on each model, drained/holder/no_holders and complete events. Any interrupted trial is incomplete. Preserve denials and stop on uncertainty. Complete independent safe work without retrying a failed load. Logs below override earlier NOT STARTED states. After G0 review safety and accuracy, continue GA GB Q0 QA QB if eligible. Cache choices require provisional.json after compute review. Quality first. No sampled-output equality requirement. Reject material fidelity loss, invalid prefix sharing or new safety issues. Treat >10% slower matched prefill or first response as a concern needing stronger evidence before adoption, never rank by single noisy latency alone.

G0 · IN PROGRESS. Exclusive ledger G0.jsonl. No retry. · 2026-12-19T23:25:26.581233+00:00 · c6da85420a

G0 · construction 1 L1 4096 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:25:31.016200+00:00 · c6da85420a

G0 · construction 1 L1 4096 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:25:33.306107+00:00 · c6da85420a

G0 · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:25:49.823352+00:00 · c6da85420a

G0 checked. Expected 202 and 515 box fit refusals before generation preserved, 796 positions reused on both changes, zero across session change, history amber correct after trimming. Teacher and cleanup present. Next GA GB Q0 in serial with independent preflight and terminal gate per ID. Same command, role conditions as matrix. Do not proceed after rejection.

GA · IN PROGRESS. Exclusive ledger GA.jsonl. No retry. · 2026-12-19T23:26:06.354959+00:00 · c6da85420a

GA · construction 1 L1 4096 512/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:26:10.879961+00:00 · c6da85420a

GA · construction 1 L1 4096 512/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:26:11.458923+00:00 · c6da85420a

GA · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:26:23.787126+00:00 · c6da85420a

GB · IN PROGRESS. Exclusive ledger GB.jsonl. No retry. · 2026-12-19T23:26:24.598526+00:00 · c6da85420a

GB · construction 1 L1 4096 256/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:26:29.057005+00:00 · c6da85420a

GB · construction 1 L1 4096 256/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:26:29.640820+00:00 · c6da85420a

GB · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:26:42.118383+00:00 · c6da85420a

Q0 · IN PROGRESS. Exclusive ledger Q0.jsonl. No retry. · 2026-12-19T23:26:43.013489+00:00 · c6da85420a

Q0 · construction 1 L2 2048 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:26:47.501608+00:00 · c6da85420a

Q0 · construction 1 L2 2048 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:26:50.140963+00:00 · c6da85420a

Q0 · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:27:53.818762+00:00 · c6da85420a

C3 partial check COMPLETE. G0/GA/GB at 512/256, 512/128, 256/128. GA and GB halve reported Metal graph to 142.26. Same responses and six teacher points. GA provisionally preferred to GB, preserving larger batch and showing slightly better matched prefill. Q0 diagnostic completed safely but reason_long FAILED to finish final JSON within 256 after short private screen. Keep it. No new control. Earlier report on still-live GB lacked released row, final completed ledger read correctly. Next QA QB serial, with identical screen inputs and strict policy plus 512 MiB. No production changes.

QA · IN PROGRESS. Exclusive ledger QA.jsonl. No retry. · 2026-12-19T23:28:10.152728+00:00 · cc5d1a197b

QA · construction 1 L2 2048 512/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:28:14.728436+00:00 · cc5d1a197b

QA · construction 1 L2 2048 512/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:28:15.834452+00:00 · cc5d1a197b

QA · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:29:19.487800+00:00 · cc5d1a197b

QB · IN PROGRESS. Exclusive ledger QB.jsonl. No retry. · 2026-12-19T23:29:20.414841+00:00 · cc5d1a197b

QB · construction 1 L2 2048 256/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:29:24.950562+00:00 · cc5d1a197b

QB · construction 1 L2 2048 256/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:29:25.722620+00:00 · cc5d1a197b

Interim offline check COMPLETE for G0/A/B, Q0/A plus fit. PYTHONPATH=. "$py" -B -m pytest -q -p no:cacheprovider "$D" -k 'not QB' passed 6 with QB still in flight. report.py now explicitly identifies partial records. Current gate waiting for QB completion, not a new run.

QB · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:30:28.959600+00:00 · cc5d1a197b

## C3 COMPLETE · C4 IN PROGRESS

All six compute trials completed. Offline checks 7 passed. Q0/QA/QB each long screen hit final cap, all seating trials valid. QA gives same graph as QB with higher long prefill. GA and QA provisionally selected for cache comparisons at 512/128. B variants rejected as no incremental reported saving. Provisional context gates use 512/256 to compare directly with G0 and B journey, independent of microbatch change. Next GF GL QF serial if safe, unchanged protected guards, F +768, L +512. QL pending review of precision impact versus estimated 16 MiB saving. No production edits.

GF · IN PROGRESS. Exclusive ledger GF.jsonl. No retry. · 2026-12-19T23:30:58.310586+00:00 · 6250aa8c65

GF · construction 1 L1 4096 512/128 F16/F16 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:31:02.977200+00:00 · 6250aa8c65

GF · construction 1 L1 4096 512/128 F16/F16 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:31:05.330531+00:00 · 6250aa8c65

GF · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:31:19.466857+00:00 · 6250aa8c65

GL · IN PROGRESS. Exclusive ledger GL.jsonl. No retry. · 2026-12-19T23:31:20.513473+00:00 · 6250aa8c65

GL · construction 1 L1 4096 512/128 Q4_0/Q4_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:31:25.122304+00:00 · 6250aa8c65

GL · construction 1 L1 4096 512/128 Q4_0/Q4_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:31:25.850428+00:00 · 6250aa8c65

GL · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:31:39.693141+00:00 · 6250aa8c65

QF · IN PROGRESS. Exclusive ledger QF.jsonl. No retry. · 2026-12-19T23:31:40.753578+00:00 · 6250aa8c65

QF · construction 1 L2 2048 512/128 F16/F16 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:31:45.295201+00:00 · 6250aa8c65

QF · construction 1 L2 2048 512/128 F16/F16 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:31:48.100987+00:00 · 6250aa8c65

QF · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:32:32.902914+00:00 · 6250aa8c65

## C4/C5 screening COMPLETE · C6/C7 next

GF 224 MiB attention, GL 63, QF 64 + 50.25 recurrent. QF longer screen produced valid but incorrect arithmetic. GF/GL matched six top tokens but GL increased drift and cold draw. QL DEFERRED as estimated 16 MiB at baseline, too small relative to uncertainty for an adoption candidate. Retain Q8_0 both. Offline verification passed 10 tests. Prefix reuse and authority negative tests passed. C5 restored-owner evidence pending journey.

Next GX then QX serial on baseline 512/256 Q8_0. Separate +1024 MiB gates. GX extra conversation and overflow probes. QX automatically performs full protected G6 B with fresh Gemma 4096 admission both sides, actual lazy Qwen owner 4096 and matching 1024/256, 72/120 worker protocol, then cold reopen. Application settings remain frozen to avoid implicit reasoning changes. Diagnostic override of lazy acquisition size only, extra policy through existing owner. QX fits the supplemental 88-row source under the worker lease without generating that probe. Check 3 ownership intervals, 1 consumption and no holders. No retry. Pending C8–11, decision, full suites if adopted, D plan and handoff.

GX · IN PROGRESS. Exclusive ledger GX.jsonl. No retry. · 2026-12-19T23:33:11.955426+00:00 · f2213253d3

GX · construction 1 L1 8192 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:33:16.487962+00:00 · f2213253d3

GX · construction 1 L1 8192 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:33:18.829707+00:00 · f2213253d3

GX · COMPLETE. 1 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:33:43.033639+00:00 · f2213253d3

QX · IN PROGRESS. Exclusive ledger QX.jsonl. No retry. · 2026-12-19T23:33:43.941240+00:00 · f2213253d3

QX · construction 1 L1 4096 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:33:48.832598+00:00 · f2213253d3

QX · construction 1 L1 4096 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:33:49.496808+00:00 · f2213253d3

QX · construction 2 L2 4096 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:33:53.911529+00:00 · f2213253d3

QX · construction 2 L2 4096 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:33:56.958177+00:00 · f2213253d3

C6 COMPLETE. GX actual 238 MiB KV, graph 292.51/36.52, 3912 positions fit and correct, 6 sheets (4 on control), amber correct, overflow properly rejected. Keep 4096 for production given matched prefill cost and protocol/overlap coupling. QX active, native fit 1099+1024+256 confirmed. No production change. Next after QX inspect all status and gates. Prepare candidate only in a disposable export before editing checkout.

C9/C10 candidate preparation IN PROGRESS in T/finalist only. c750363 duplicate export + B observer patch. Intended candidate 512/128 both roles, original sizes and Q8_0, only for matched protected sequential application. Keep default concurrent and unqualified tuples at 512/256. No changes in checkout until real candidate qualifies. If interrupted inspect this temporary app relative to T/tracked/app before doing more.

QX · construction 3 L1 4096 512/256 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:34:55.726008+00:00 · f2213253d3

QX · construction 3 L1 4096 512/256 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:34:58.012282+00:00 · f2213253d3

QX · COMPLETE. 3 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:35:10.911729+00:00 · f2213253d3

Candidate preparation milestone. T/finalist temporary app only via T/candidate.py. Factory pins microbatch 128 to protected qualified paths, sizes, contexts and host, no policy threshold change. Review restoration exception handling and targeted tests before candidate qualification. QX finished, independent from this temporary export.

C7 COMPLETE. QX at f221325, 3 constructions exit 0. Actual Qwen 4096, attention 68, recurrent 50.25, compute 260.51/18.01. B fit 272, 1023 private + boundary + 97 final, correct Pine $93 / $7, consumed once, follow-up Moss, reopened 5 messages with 1 receipt/continuation and zero pending. No holders or leases. C8 estimate COMPLETE. Even 19.54 tok/s needs about 105 s for 2048 private, beyond 72. Longer live work and Qwen 8192 DEFERRED. C9 provisional 512/128 Q8_0 at default contexts for explicitly protected matched deployment only. Do not change default concurrent behavior. Next tighten temporary restoration handling so stat exceptions go through the existing failed-restore path, add tests, then consider C11. No live production changes.

C10 candidate in T/finalist ready. Initial 9 selector cases passed. Moved fresh selection inside restoration callback, kept disabled thinking and nonautomatic modes on prior factory. Finalized tests by separating role match from fixture stat checks. Next run candidate gates before C11. Production checkout still untouched.

## Candidate targeted gates COMPLETE · C11 IN PROGRESS

T/finalist export only. Ran AKANE_NEXT_L2_CONCURRENT=false "$py" -B -m pytest -q tests/test_step7s8c.py tests/test_lazy_duplex.py tests/test_independent_runtime.py tests/test_native.py tests/test_step7s6f.py (99 + 47). Diagnostic comparator initially assumed a digest existed for the refused G0 expanded prompt. Fixed to verify absence, extra fit and 3238/4458 changed history explicitly. Now 12 offline passed. No weighted retry.

Next exact command from repo root with exports above. One protected GI journey, no constructor override, candidate hashes in ledger. GI checks actual 512/128 Q8_0 on both roles at 4096/2048. Retain original policy. New graph reservations are lower, no extra buffers or context, individual conservative screens passed, no evidence of additional post-weight demand. Real production guard values are appropriate here. If GI fails retain existing checkout. No checkout production modification yet. On interruption T/finalist app and tests/test_step7s8c.py are candidate source of truth.
```sh
cd "$T/finalist"
PYTHONPATH="$D" "$py" -B - GI < "$D/run.py" > "$T/GI.out" 2> "$T/GI.err"
```

GI · IN PROGRESS. Exclusive ledger GI.jsonl. No retry. · 2026-12-19T23:37:23.831166+00:00 · d2d2b814fc

GI · construction 1 L1 4096 512/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:37:28.741873+00:00 · d2d2b814fc

GI · construction 1 L1 4096 512/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:37:29.918936+00:00 · d2d2b814fc

GI · construction 2 L2 2048 512/128 Q8_0/Q8_0 IN PROGRESS. Check ledger and ownership before continuing. · 2026-12-19T23:37:34.106704+00:00 · d2d2b814fc

GI · construction 2 L2 2048 512/128 Q8_0/Q8_0 COMPLETE. Work and cleanup IN PROGRESS. · 2026-12-19T23:37:36.716509+00:00 · d2d2b814fc

GI · COMPLETE. 2 constructions. No holders. Inspect results before next gate. · 2026-12-19T23:37:50.015242+00:00 · d2d2b814fc

## GI qualification BLOCKED · C9/C10 decision COMPLETE

Previous COMPLETE event means observer reached cleanup. **Actual finalist BLOCKED.** Both 512/128 owners constructed. GI worker pressure 2, cancelled by native_resource_guard at 161 private positions, zero final. Fresh Gemma admission denied on pressure 2. No restoration construction. No finding, receipt, consumption, continuation or follow-up. Same store cold reopened with two messages, zero pending. Drained, both holders clear and pressure back to 1. Do not retry or seek a narrower adoption. Preserve the failed candidate in a diagnostic patch only.

Final selection G4096 Q2048, both 512/256 Q8_0/Q8_0, existing reasoning and B policy unchanged. **No production changes.** All weighted attempts finished. No active processes or leases from measurement. No additional inference. Next verify GI rejection evidence, preserve candidate diff, recheck references and scope, finish handoff and D design. Reuse full suites only for unchanged production. GI candidate is not a shipping change.

## Offline verification COMPLETE

Preserved the unadopted finalist source as diagnostic-only.patch. Applied with patch -p1 in T/review (git archive c750363 app tests), compared all three app file hashes against GI and test bytes against T/finalist. Never apply this to production. Ran PYTHONPATH=. "$py" -B -m pytest -q -p no:cacheprovider "$D" (13 passed), "$py" -B "$D/report.py" GI, "$py" -B "$D/tables.py" > "$T/tables.md". Confirmed GI pressure refusal with current policy on both denied readings. Rechecked historical references in A via "$py" /private/tmp/akane7b.zdGApwq4/checkrefs.py and diff to docs/step7s8a/regression.txt lines 1–10. Final app unchanged. Next finish handoff from T/opening.md, T/tables.md and T/findings.md plus GI decision, before/after comparison, 17 verdicts and D plan. No additional runs.

Handoff verification COMPLETE at evidence dbf4bf07ab034c025e725cb94f2189080659b819. 17 verdicts, 20 handoff and 7 README links, table widths and 12 terminal ledgers checked. 15 successful constructions and releases, one cancelled generation with restoration refused before construction. git diff --check and git diff --exit-code c750363 HEAD -- app tests scripts clean. Scope and preexisting 2 staged/8 working path fingerprints, untracked 6329 and ignored 34 inventories match. shasum -c H/assets H/mouth 202 passed. Final log closure IN PROGRESS. Next commit verified handoff, close logs and stop.
