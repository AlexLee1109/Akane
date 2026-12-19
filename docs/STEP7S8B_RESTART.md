# 7S8B restart · COMPLETE

Objective — calibrate existing resource admission on the 18 GiB M3 Pro. Preserve every guard. No overlap. One session only, no child agents, no push. User instructions in the 7S8B pasted request (local attachment 63cd6314-8eef-436a-b0ec-dea85fe648c6).

## Final state · COMPLETE

**PASS WITH LIMITATIONS. No further 7S8B work is pending.** [Final handoff](STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md) and all evidence complete at Git HEAD `6423716f91d0426004199ef7f10469c893240b9f`. Final Git HEAD including the log closure is the immediate child of that checkpoint touching only this file and STEP7S8B_PROGRESS.md. Resolve its full ID in this checkout or descendants using the following command.

```sh
git rev-list --first-parent --reverse 6423716f91d0426004199ef7f10469c893240b9f..HEAD | head -1
```

Final app tree `59416aaae3698016f091f27eed3331a9f0b9e12b`. At handoff git diff --check and path scope passed, staged and working binary fingerprints matched A, 6329 untracked and 34 ignored inventories matched, 202 asset checks passed. No push. Outcome A retains 5632/7680 MiB, 1536 reserve, 7168/9216 entry, 512 included after weights, 10% floor and all pressure, paging, ownership and recovery checks unchanged. No production changes or outstanding phase tests. One guarded journey completed. No rejected, failed or interrupted B attempts. Do not rerun.

ISSUES remain for paired capacity, sustained reliability, near-floor construction and incomplete Metal accounting. H01, J04, T05 and suspended 7S7 concerns remain open. DEFERRED next phase 7S8C KV-cache and compute-buffer optimization. Stop. On separate authorization first confirm the frozen tuple in the handoff, inspect installed Metal format support and plan the bounded single-role 512/256 versus 512/128 and 256/128 comparison. No C execution in this phase.

## Historical checkpoints in execution order

The following actions and status markers describe earlier points only. The final state above supersedes them.

IN PROGRESS initial inventory. Resolve git rev-parse HEAD HEAD:app and inspect workspace before proceeding. Read STEP7S8A_RUNTIME_BASELINE_HANDOFF.md and step7s8a/README.md. Preserve staged, working, untracked and ignored paths including all UI, artwork, Celestial resources, private storage and credentials. Use only synthetic profiles. No change to production, model, sampling, deadlines or safety settings. NOT STARTED replay, adverse checks, weighted work, decision, verification and handoff. No model runs or modifications yet. On interruption inspect the ledger, processes and model holders before resuming. Never repeat completed work or retry a guard failure.

## Inventory COMPLETE · 19 Dec UTC, 18 Dec local

Start and last verified HEAD eef7fe6c78546bc57031f22e42f1b62d1b7d8ef1, parent 8377f8181830f1751b029540dddbee1dd683328b, app 59416aaae3698016f091f27eed3331a9f0b9e12b. Current HEAD resolves via git rev-parse HEAD (use latest checkpoint below). git status -sb -uno showed main +28, two staged UI files and eight working paths. git diff --cached --binary and git diff --binary piped to shasum match STEP7S8A_PROGRESS.md, as do git ls-files --others --exclude-standard -z excluding B files (6329), git ls-files --others --ignored --exclude-standard --directory (34) and shasum -c on both H manifests (202 rows).

Commands from repository root in zsh. Reuse this disposable export, never copy personal data.

```sh
export R="$PWD" py="$PWD/.venv/bin/python" T=/private/tmp/akane8b.DALfRG3m H=/private/tmp/akane6h.qaNv2UoZ D="$PWD/docs/step7s8b"
# T created by mktemp -d /private/tmp/akane8b.XXXXXXXX
mkdir "$D" "$T/tracked"
git archive HEAD app tests scripts docs pyproject.toml | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
"$py" -B - < docs/step7s8a/config.py > "$T/config.json"
cmp "$T/config.json" docs/step7s8a/config.json
```

Effective config unchanged. Independent lazy, automatic async on, concurrent enabled by default, protected sequential selection only in measurement. Gemma 4 E4B IT QAT UD-Q4_K_XL 4096, no thinking, 256/64/384, seed 320. Qwen3.5-9B Q4_K_M 2048, thinking 1024/256, 72/120 s, seed 84121. Metal mmap all layers, flash Q8_0 K/V, 512/256, six threads per model on 0.3.38. Keep sampling as recorded in step7s8a/idle.jsonl. Matched policy 5632/7680 MiB plus 1536 reserve, 7168/9216 entry, 512 inside cold allowance after weights. Availability 10%, pressure 1 and swap/pageout 0/8 MiB except resident foreground permits 2 and 32/32. Fresh restoration, monitoring, exclusivity, cancellation, cooldown and holder checks mandatory. No forced pressure.

IN PROGRESS B1. Next run no-load replay from 7S8A ledgers. Then B2 adverse records and targeted tests. B3/B6 one integrated B only if safe. B4/5 assess retention, verify and hand off. Question — do the observed margins justify changing either allowance? Production untouched. References STEP7S5_ISSUES.md, STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md, STEP7S6H_FINAL_ARCHITECTURE_HANDOFF.md, STEP7S4_FOREGROUND_RESPONSIVENESS_HANDOFF.md, STEP7S8A_PROGRESS.md and STEP7S8A_RUNTIME_BASELINE_HANDOFF.md under docs. No allowance meter assumed.

## B1 COMPLETE

Ran `PYTHONPATH=. "$py" -B "$D/replay.py"` before loads. Saved policy-before.json and replay.jsonl (686 references including duplicate/exported readings, 427 in-interval guards, no replay denials). Preserve originals. B1 checkpoint resolves with git log -1 --format=%H -- docs/step7s8b/replay.jsonl. Next B2 replay G6, H and S4 then deterministic tests in export. No weighted attempts, edits to production or failures.

## B2 COMPLETE · B1 cda164d8cb8574825433fd3e135363f0c57b4fa3

Ran `PYTHONPATH=. "$py" -B "$D/adverse.py"`. Verified historical figures in the two local handoffs (digests in verification.txt), git show 469b478d:docs/STEP7S4CD_HANDOFF.md and six G6/H ledgers. Adverse evidence is distinct from deterministic coverage. Pressure stops and successful retries both retained. No pressure induced.

```sh
cd "$T/tracked"
export AKANE_NEXT_L2_CONCURRENT=false
"$py" -B -m pytest -q tests/test_lazy_duplex.py tests/test_independent_runtime.py tests/test_native.py tests/test_step7s6f.py
"$py" -B -m pytest -q -p no:cacheprovider "$D/test_calibration.py"
```

89 + 47 subtests and 20 boundary cases passed. No B weighted attempts. Production unchanged. Next verify inventories then instrument only the disposable copy of A for a single protected B and follow-up with same-store cold reopen. Measure release asynchronously without sleeping between roles. Use store.open_session(sid,with_entries=True) for continuation-inclusive rows. No additional trials. Retention favored pending observation. Still outstanding measurement, analysis, artifact checks and handoff.

Regression inventory COMPLETE. Ran sh "$H/over.sh" maintained, "$py" -B -m pytest -q --collect-only tests in both exports, node --test tests/*.cjs from tracked. 332/1070 collected, 17 frontend passed. diff -qr excluding __pycache__ and .pytest_cache for app, tests and scripts in both exports vs /private/tmp/akane8a.N5aBeWJo clean. Ran "$py" /private/tmp/akane7b.zdGApwq4/checkrefs.py there and compared to regression.txt lines 1–10. Prior full suites, G3 and frozen outputs reused. Next instrument A in T only.

## B3/B6 IN PROGRESS · verified B2 0bf65237990ffb262131a341db0b76b24261147f

One weighted attempt authorized and reserved here before launch. Check current HEAD via git rev-parse HEAD and identify launch checkpoint via git log -1 --format=%H -- docs/step7s8b/journey.patch. Verified sysctl, GGUF stat and version in verification.txt. Adapted the disposable A observer via $T/adapt.py and extended only test listener startup polling (5 to 25 s). The reproducible diff is journey.patch, checked with git apply --check from R. No production changes. Use sequential G6 B, AFTER, shutdown and immediate same-store cold reopen. Two Gemma intervals seed 320 and one Qwen seed 84121 at most. No additional workloads. Scheduled samples are observational. Never bypass policy or repeat admission for a better result.

```sh
# Shell exports per Inventory. Already patched T. For a new export only, apply journey.patch there with patch -p1.
cd "$T/tracked"
B_LEDGER="$D/measurements.jsonl" "$py" -B - application < docs/step7s8a/run.py > ../journey.out 2> ../journey.err
```

Exact next action if ledger absent and launch has never occurred is the above command. On interruption first inspect git status -sb -uno, exclusive ledger tail, T/journey.out and .err, ps -axo pid,rss,comm, lsof -t on both GGUFs and T/synthetic under the private temporary directory. Do not copy private data or raw stderr into git. An interrupted run is incomplete. Preserve all outcomes, check cleanup and reopen in the same profile without further loads. After exit record outcome here, then replay, analyze, test artifacts, hand off. No retries.

## B3/B6 COMPLETE · launch checkpoint c52f4247f500be1f110bb8c377ca3a017df5a57d

One attempt, exit 0. No denials, failures, interruptions or retries in B. measurements.jsonl flushed through no_holders at 105.856 s. 181 guards, normal pressure, stable swap. G→Q→G complete, exact authorized source, persisted acknowledgment and one consumed continuation. Follow-up Moss. Same-store cold reopen matched five messages, revision 2, one receipt and continuation keyed by task, zero pending. No active lease, queues, worker, live owners or holders at teardown. T/synthetic retained through reopen. Do not rerun. Raw logs remain temporary. No production changes.

Ran PYTHONPATH=. "$py" -B "$D/report.py" > "$T/report". Next review computed intervals, finish evidence tests, document B4/5 retention and 7S8C plan, verify workspace and hand off. Application tree unchanged.

Evidence verification COMPLETE. PYTHONPATH=. "$py" -B -m pytest -q -p no:cacheprovider "$D" passed 24 cases including the same 20 boundary tests. Verified all 181 recorded checks against exact baselines, task persistence, consumption order, cleanup, historical and adverse artifact regeneration. Next document retention, phase verdicts and C plan. No further loads, production changes or full reruns needed.

## B4/B5 COMPLETE · measured checkpoint 79d94fcb0c3b61ef265fa81c93cac646ffb0e083

Outcome A. Retain matched and fallback policy in full. No production edits. Added second verified historical refusal in adverse.py (7S4 foreground line 31) and reran adverse.py and offline tests, 24 passed. All measured weights-to-context declines in B exceeded 512 MiB host-wide. This is not allocator evidence. No threshold-edge qualification. Staged, working, untracked and ignored fingerprints matched A at 79d94fc and shasum -c on H/assets and H/mouth passed 202 rows. Exact next action write handoff and C design, check scope and close restart log. C execution DEFERRED.

Handoff drafted at docs/STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md. IN PROGRESS final scope, consistency and workspace verification. Next save handoff checkpoint, record hash here and close logs. Do not run C.

Handoff validation COMPLETE. Checked all relative links, 13 verdicts, JSONL parsing and clean patch -p1 reproduction under T/patchcheck against both measured files by cmp. git diff --check eef7fe6 HEAD clean. Next commit the handoff, verify final workspace and mark phase COMPLETE in logs.
