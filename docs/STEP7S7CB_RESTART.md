# 7S7C-B · ISSUES · closed

Resume only this phase. [Full original instructions](step7s7cb/REQUEST.md). Recover the regression baseline, isolate evidence selection from interpretation, test state-dependent instruction composition and single-pass public generation for genuine conversational and multi-turn gains. One session, no delegation to agents, push, training, extra passes, classifiers, scripts for personality, new models or persistent state. Keep L1 Gemma, L2 Qwen, L3 approved memory, Kokoro, profiles and guards intact. Keep trials in disposable exports. Defer later phases.

Started on main at 3e7f8d6a7df01f44739d7d5d962b53c06cdd2a35, app fba08f6181ce1fb5903813c8c6f31d978397c931, identical to 3d9c0c9. Current checkpoint is the commit containing this file plus any later work shown below. Run from the Akane root.

```sh
git log --oneline 3e7f8d6..HEAD
git rev-parse HEAD HEAD:app
git status --short -uno
git ls-files --others --exclude-standard | wc -l
cat docs/step7s7cb/{PROGRESS,IMPLEMENTATION_PLAN,ARCHITECTURE_AND_FAILURE_ANALYSIS,VERIFICATION}.md
```

Protect all 52 preexisting unstaged paths (.gitignore, pyproject.toml, scripts/build_local_popup.py, website deletions and two deleted 7S7C-A drafts) and 6,296 unrelated untracked files including local tests and scripts (6,303 including the seven existing CB drafts). No staging outside explicit phase paths. For rollback revert only phase commits newest first in a separate clean checkout. Never clean/reset this tree. No live session or data migration.

Read STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md and STEP7S7CA_RESTART.md with step7s7ca/{results.json,regression.txt,VERIFICATION.md}. 7S7C Grounded and A placement are rejected, unmatched and known. A reported seven tracked and nineteen maintained pytest failures, including transport, projection, instructions, fitting and imports. Historical counts are not new results. No experimental settings or production changes at intake. All new mechanisms, regression fixes and qualification pending. No blocker observed.

Next action at intake is to run the export procedure in docs/step7s7c/VERIFICATION.md with 3e7f8d6, omitting the trial, followed by the independent commands in docs/step7s7ca/VERIFICATION.md. Use new scratch paths.

## Reconciliation checkpoint

Seven pre-existing CB drafts include the byte-identical full request. No local Akane skills or AGENTS file found. Ignored runtime and avatar assets stay outside exports. Unstaged binary diff SHA256 e8949ef1be60e925fd1e40eb1e354e47985f18ecdcba026704b70aa8e60fd00b. Intake lists /private/tmp/cb-start.{status,files}. Compare with git diff --binary | shasum -a 256. Current app unchanged. Next read /private/tmp/cb-repro/{tracked,maintained}.{verify,pytest,node}.log and match failures to A. Recreate only if missing with bash docs/step7s7cb/regression.sh 3e7f8d6 /private/tmp/cb-repro-new from the original checkout with loopback. The first export cb-initial stopped before running tests due to extra ignored local assets. The corrected driver compares tracked sources.

## After 2628550

Reproduction complete (before.txt). Freeze and audit in step7s7cb. Focused speech and startup 6/6. Only production change so far is deferred NumPy import. No native or adaptive trial yet. Next inspect the contradictory transient and protected-fit tests in tests/test_l1_context_reliability.py versus test_interaction.py and test_automatic_context.py. Preserve failed outcome separately from model-visible dialogue and eliminate redundant prepare calls. Then pin current resources, verify incremental segment and quote precedence and isolate the 360 ms synthetic overlap clock. Rerun regression.sh HEAD with a new path and guarded V1 before comparisons. Keep protected execution, no tuning on fresh.json.

4. Resumed at b61b36c, tree d5f6715 with four pending edits, unrelated diff unchanged. Implemented transient outcome retention, filtered replay, single preparation and current resource pin. Maintained corrections only in maintained.patch applied inside exports. Focus 61 passed, two fixture errors corrected (protected failure was itself retained, and accidental duplicate setup). Four affected tests passed separately. Next bash docs/step7s7cb/regression.sh HEAD /private/tmp/cb-fixed then guarded vocabulary and native screens.

5. Recovery a167bc5 tree 6acdaae683ef6655d979ac4e81c9b47f15029629. after.txt records 404 tracked and 1150 maintained passes with overlay, verifiers and Node green. Restored explicit capacity assertion in final overlay after export, rerun that test at close. Guarded V1 9/9 released. Isolated source, scope and public implemented, host checks 2/2. Scratch /private/tmp/cb-fixed includes live export and logs. Check baseline-fit.jsonl complete and released then bash docs/step7s7cb/native.sh /private/tmp/cb-fixed source fit. Continue recall, known screens, protected, controlled, speech and only eligible fresh comparisons. No experimental production change.

6. ed5b724 native harness. baseline-fit and source-fit released. All three turns preserved in both cases. 94 quote tokens fit at 3821/3822 plus 256 versus no quote at 3727/3728. Both source replies asserted “My favorite glaze for the pottery fair is speckled jade.” including after amber. Reject for ownership and recency. Next inspect current series in /private/tmp/cb-fixed (VERIFICATION.md order), preserve and sanitize finished ledgers. Do not duplicate batches.

7. a056377. Baseline and scope screens complete and released. Sanitize public-screen as above when complete then run .venv/bin/python -B docs/step7s7cb/reduce.py blind. Chronology alternative implemented and host tested. After series release, bash docs/step7s7cb/series.sh /private/tmp/cb-fixed chronology-fit. Keep unqualified arms out of production.

8. Screen all 3 arms 23 turns each and recipe baseline/scope complete. See VERIFICATION.md decision. Screen blind review.txt frozen. Scope rejected. After current series release run series.sh /private/tmp/cb-fixed chronology-fit public-fresh baseline-fresh public-controlled public-speech. Keep thresholds unchanged. Add fresh review and final results, handoff.

9. First series safely released. Real and controlled printing both correct, outage honest, two PCM leads 79–83 ms after text finished. First chronology attempt failed before native entry from observer import collision, fixed as logged in VERIFICATION.md. Fresh series now running (public-fresh baseline-fresh public-controlled public-speech). After release run bash docs/step7s7cb/series.sh /private/tmp/cb-fixed chronology-fit. Copy complete results, use held.py for frozen review, finish reducer and handoff.

10. 286a474. Coverage driver frozen for 15 more baseline singles and 7 threads. Run bash docs/step7s7cb/series.sh /private/tmp/cb-fixed chronology-fit baseline-coverage after fresh series releases. Keep original attempts. Use held.py, write held.txt then reduce.py. Confirm guards, overlay, review, tree and handoff. No other phase.

11. ad3a0c7. Held review complete and decoded. Public 11/6/7, thread 5/0/1 but false timer action, +21.6% draws, reject. Earlier carrier fixed ownership on two pressure probes but still lost amber. Native controlled and speech complete. Remaining work is to check baseline-coverage release, copy its ledger, reproduce results via reduce.py, finish /private/tmp/cb-fixed/handoff.md and verify unrelated hashes.

## Final state supersedes all intermediate next actions

**ISSUES. Evaluation finished.** Last production commit a167bc5, app 6acdaae683ef6655d979ac4e81c9b47f15029629. Closing commit is the addition of docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md. Run git log -1 --diff-filter=A --format=%H -- docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md. No pending CB edits or model links. Original 52 tracked changes and 6,296 untracked paths preserved. Local speech preference remains false. Evidence and procedures in step7s7cb are sufficient without scratch for offline checks, except that the maintained suite uses local files. Full logs remain at /private/tmp/cb-fixed. No push.

Completed recovery, architecture, separate adaptive context and instruction trials, public conditioning, protected, speech, masked fresh qualification and baseline coverage. 106/106 baseline turns. Seven phase tests passed. Public improved six-thread mean 4.167 → 5.417 but 11/6/7 overall, false timer claim, excess draws. Scope and both evidence alternatives rejected independently. No viable combination. No safe split sampler, additional inference or new persistent state. Physical playback and simultaneous inference untested. Only regression fixes adopted. No remaining implementation in this phase. Do not rerun closed or rejected trials. Next verification only if needed is the final offline block of step7s7cb/VERIFICATION.md. Do not start another phase. Revert a167bc5 then b61b36c in a separate clean checkout for production-only rollback.
