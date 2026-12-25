# 7S7C-A restart

The phase began at 3d9c0c9 on local main. No production edit is pending. Current app tree fba08f6181ce1fb5903813c8c6f31d978397c931 is the ffca01d tree. Keep the existing changes outside these experiments. Use [progress](step7s7ca/PROGRESS.md) for the chronological decision record, [protocol](step7s7ca/VERIFICATION.md) for export details and [handoff](STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md) for the final decision.

## Offline verification

From the repository root, with the checkout interpreter and Node, run these checks without loading weights or opening personal sessions.

```sh
git log --diff-filter=A -1 --format=%H -- docs/STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md
git diff --exit-code 3d9c0c9 -- app
git rev-parse HEAD:app
.venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s7ca/test_evidence.py
node --test docs/step7s7ca/voice.cjs
.venv/bin/python -B docs/step7s7ca/compare_ca.py report | cmp - docs/step7s7ca/results.json
```

At evidence commit 9a59107 a clean export of app, pyproject.toml, docs/step7s7c and docs/step7s7ca passed 19 Python tests and one Node test. The reduction matched results.json byte for byte. These checks verify the evidence. The [default regression failures](step7s7ca/regression.txt) remain open.

## Limits on reuse

Retain all ledgers including adverse outcomes. Both 7S7C splits, the December 24 draft and the December 25 fresh set are now development material. No further tuning on them counts as held qualification. The application itself needs no rollback. For evidence-only rollback use a separate clean checkout and revert this session's commits newest first through 72b8a05. Restore the operator's original missing working files only at their request. Do not reset or clean the shared checkout.

If further investigation is authorized, isolate **pressure10** first. A newer correction and unrelated bulk text share one turn. The L3 approval can be correct as a historical quote yet wrong as the current answer. Preserve trusted source ownership, exact approved content and the newer correction together. Compare it to **crown-320.3**, where the complete context was visible and the model still assigned credit incorrectly. For background work compare the stored validated final finding to the delivered answer, separately from job status. Avoid another sweep of personality descriptions.

Any future weighted test requires a fresh isolated export, private synthetic profile, qualified local binding, healthy pressure and paging readings, and verified free model holders. Leave concurrency off. Never retry after an unsafe resource event. Existing 7S8H-B deferral stands. No later phase is started by this handoff.
