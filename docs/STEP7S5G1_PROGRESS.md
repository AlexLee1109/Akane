# 7S5G.1 progress · December 13, 2026

## Repository and register

Started on main, 92181b79c4f490d2333a5abea650044c71e21848, eight ahead, empty index diff. Nine pre-existing unstaged edits (+434/−131) in conversation/native.py, companion next_adapter and server, UI assets, popup, app.js, index.html, runtime-settings.js and styles.css. Preserve these and local-only material (6,333 untracked paths including 52 Python test modules, two Node files and a JSON fixture). Initial git diff piped to shasum gave 4907fd4ffbc23dd28b67e5873d20ac0bbfe3c512. Checked git status --porcelain --untracked-files=all, git log --oneline -14, git diff --stat and git diff --cached.

Reviewed all 30 old rows against 469b478d:docs/STEP7S4CD_HANDOFF.md, /private/tmp/akane-7s5a/handoff-draft.md (incomplete), B, B.1 and transcript, A.1, C and ledger, D through F handoffs, progress and measurements. Separate routing from arithmetic, missing evidence from attribution, fitting from completeness and safety cancellation from model output. Combine repeated suite gaps. Preserve E's failed public conclusion despite F's correct isolated interpretation. Next verify baseline before production changes.

## Original baseline

Host loopback and counters available. No holders from lsof models/*.gguf. Header and settings checks passed with Python 3.13.3, pytest 9.1.1, llama-cpp-python 0.3.38, GPU offload available, Node 20.12.1. Only shared MODEL_PATH override, no saved preferences. No inference or preference edits.

- .venv/bin/python -m pytest -q -rs tests passed 968 + 464 subtests. node --test tests/*.cjs passed 15.
- git archive HEAD app scripts tests pyproject.toml into a new directory, same interpreter there passed 229 + 215 subtests, one Qwen vocabulary skip. Both collections succeeded.
- AKANE_NEXT_L2_CONCURRENT=false .venv/bin/python -m scripts.evaluate_step7s5b and suffixes d, f separately produced 46, 38, 50 rows. B 23/23, D 11/11 + 4/5 (crates absent), F 23/23 + 6/6 and local control per role, zero flagged distractors or duplicates. Token maxima 3415/734, 3068/319, 3530/504 respectively. Next isolate the missing tests and compact indicator.

## Collection inventory

Compared node IDs from python -m pytest --collect-only -q tests. 230 clean IDs, all present in 968 workspace IDs. Adding tests/*.py alone to a fresh export gave 22 collection errors. Adding scripts/*.py and tests/fixtures reproduced all IDs. Execution without local data gave 939 passes + 442 subtests, 13 failures, 15 setup errors, one skip. Missing files were docs/step5b-baseline-character.md, docs/step7b-planning/gguf.json and the local Qwen GGUF. Recheck with these dependencies and committed app. No blanket restoration.

Full overlay with missing docs and a model directory link passed 968 + 464 against untouched committed app. No test required the nine edits, local pytest.ini, app/companion/memory_reset.py or saved preferences. Keep the wider collection local for 7S6H.

## Historical frontend

Recovered just three Node tests from 469b478d under app/tests in the disposable export. With the two local suites, 17/18 passed. test_automatic_delivery.cjs line 36 omitted the app.js URL initialization when slicing renderBackgroundTasks. Retained that regression under tests with production startup declarations and an empty browser query for the full popup. All existing assertions preserved. Workspace 16/16 and isolated substitution 18/18. No UI shim or edits. Next test authority and persistence at publication, restart and commit, then prompt pressure.

## Authority and persistence audit

Host verifies exact u0, scope, lease, cancellation, profile, revision and incarnation. Found gaps after the initial checks. New synthetic tests on original app failed six of seven probes. A mismatched profile handle with otherwise identical session fields could pin local work. Approval-based pending recovery survived delete, supersession or ambiguous legacy deletion. A withdrawal injected after final validation still allowed explicit delivery. Cyclic legacy ancestry correctly withheld. Real Gemma template with six long pairs and a correction rejected the whole continuation before history trimming. Reproduce with AKANE_NEXT_L2_CONCURRENT=false .venv/bin/python -m pytest -q --tb=short tests/test_{step7s5f,late_delivery,automatic_finding_delivery}.py -k 'foreign_profile_handle or withdrawal_between or pending_approval or cyclic_legacy or real_template'. Next bind pending evidence to live approvals, recheck receipts at durable writes and fit optional pre-task history. No broader permission, prompt or context changes.

## Retained fixes

First focused run passed 228 + 50 subtests. Host rejects foreign handles before pin/recovery. Reused the archive reader and approval IDs at publication and recovery, and rechecked the pending finding at claim and under both transcript write locks. No migration. Kept explicit attachment limits and trimmed only earlier dialogue in the automatic continuation loop. Follow-up review covered the latest-task carrier case, preserved worker-used turns, added withdrawal at automatic commit and an ordered-source denial. Next run focused and full gates, compare evidence rows, then verify the staged export.

Expanded focused run passed 231 + 50. Real tokenizer probes measured 499 instructions, 612 + 64 acknowledgment, Qwen 394/1024/256, 1594/198/256 and safe rejection. Refined trimming to allow unrelated pairs around a protected exchange. Added old ID-bearing pre-digest, missing scoped digest and excessive JSON nesting cases. Keep both existing synthetic Node suites byte-for-byte as essential frontend coverage after passing them against committed UI. Next compare final focused, workspace and checkpoint results.

## Final regression qualification

Frozen app, scripts, tests and pyproject.toml index listing SHA-1 19d822d1d56fa27ea27fec85455a0a7b921bd30f (git ls-files --stage piped to shasum). Focused 234 + 50 subtests, complete workspace 981 + 464, staged export 240 + 215 with three vocabulary skips. Linking local models to that export yielded 243 + 215 with zero skips. Both Node runs passed 16. No maintained failures or collection errors. All 134 fitted rows agree with baseline, F and model-linked export after removing only millisecond fields. No fresh weighted generation.

Register maps all 30 prior rows to stable IDs, with new S01–S04 denial cases and later-phase owners. PASS WITH LIMITATIONS. See [handoff](STEP7S5G1_ENGINEERING_CLOSURE_HANDOFF.md) for exact commands, change totals, verdicts and the next assignment. Check the phase-only diff and commit locally. Stop at G.1. Next authorized section starts with R01–R03.
