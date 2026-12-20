# 7S8F verification

Initial private directory T=/private/tmp/akane8f.31I2YS1Z. D is the absolute docs/step7s8f directory, py the repository .venv/bin/python, both exported. From repo root used git archive 616e9a8 app tests scripts pyproject.toml docs/step7s8{a,b,c,e,f0} piped to tar -xf - -C "$T/base". Applied patch -p1 < docs/step7s8b/journey.patch inside the private export to the B observer and HTTP fixture only. Built cc -Wall -Wextra -Werror -o "$T/file_pages" docs/step7s8f0/file_pages.c. Copied the current production sources and tracked case file into the export before testing. No personal store. Used ln -s "$PWD/models" "$T/base/models" for live probes only. Model-free cases run before linking or in separate exports.

Initial PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_comparison.py OUT piped to diff - docs/step7s8f0/output.json passed with pipefail. Checked app, configuration allowlist, workspace, model lengths, installed versions and holders against F0. Four new profile tests passed standalone. In the model-free export the focused command passed 100 tests and 32 subtests with two local vocabulary skips. Ephemeral listener and Metal cases run with sandbox approval.

```sh
cd "$T/base"
PYTHONPATH=.:tests AKANE_NEXT_L2_CONCURRENT=false "$py" -B -m pytest -q --tb=short -p no:cacheprovider tests/test_{step7s8f,lazy_duplex,native,step7s6f,step7s6d,automatic_finding_delivery}.py docs/step7s8e/test_recovery.py
PYTHONPATH=.:docs/step7s8c "$py" -B "$D/gemma.py" G1
PYTHONPATH=.:docs/step7s8c "$py" -B "$D/rollback.py" G1A
```

Cases are closed, do not rerun. Each has a separate preregistration, fresh process, exclusive ledger, harness hash, app file hashes, actual configuration, guard and release records. Rollback.py uses gemma.py with the stock environment override and stock assertions only. Reproduce offline from repository root with PYTHONPATH=. .venv/bin/python -B docs/step7s8f/report.py G1 G1A. Maximum guard gap in this first report includes a deliberate two-second no-owner observation. Synthetic public text and diagnostic counts only.

G2 with updated production sources in T/base, same observer and model link. PYTHONPATH=.:tests "$py" -B -m pytest -q --tb=short -p no:cacheprovider tests/test_{step7s8f,native,step7s6f}.py passed 48 tests, 21 subtests. PYTHONPATH=.:docs/step7s8c "$py" -B "$D/one_row.py" G2 ran once. The wrapper observes every batch before native invocation. Offline from root, PYTHONPATH=. .venv/bin/python -B docs/step7s8f/report.py G2 reproduced gemma-row.json.

Q1 tracked fixture command as G2 passed 49 tests and 21 subtests before and after Q wiring. From T/base, PYTHONPATH=.:docs/step7s8c "$py" -B "$D/journey.py" Q1. Exclusive ledger. One production HTTP journey. Offline PYTHONPATH=. .venv/bin/python -B docs/step7s8f/report.py Q1. G1/G1A and G2 reductions predate the extra HTTP and guard-duration fields added to the reducer in Q1. Compare earlier fields by name.

Private fixture directory T/fixture from git archive 8703de5 app tests scripts pyproject.toml docs/step7s8{a,b,c,e}, no weights. Copied current production files and test_step7s8f.py and test_lazy_duplex.py. Same focused selection passed 114, 32 subtests, 2 skipped. T/base live export updated separately. PYTHONPATH=.:docs/step7s8c "$py" -B "$D/protected.py" P1 from T/base. Report command from root with P1. Never replay.

S1 on export at e1bcdff, same command with "$D/synthesis.py" S1. Public synthesis only, P1 scratch required and never imported to a real store. Offline report.py S1. Both ledger synthesis events must have same=true.

Cooperative change at e1bcdff plus copied sources in T/fixture. Focused command as above. 125 passed initially then 126 including PID checks. Two skips and 32 subtests both times. S1 exit 0 and lsof exit 1 for each path.

Focused fixture on e2cb631 plus G remote-boundary changes. 127 passed with 32 subtests and two skips. Synthetic endpoint object only.

## Final production tree

App tree 055753b38342be4c824b4895854f0cf6590bf9cb at 1d08abc. Replaced the changed app files from the workspace in T/base before X1. All 37 Python file hashes matched the committed version in each case. Source and harness identity are checked offline. X1 was the only paired attempt. Original invocation from T/base with the same py and D as above was PYTHONPATH=.:docs/step7s8c "$py" -B "$D/paired.py" X1. It exited 1 at the assertion on the recorded denial after the cold turn. No retry. The paired observer permits a second owner only for Q after G, supplies the exact candidate tuple in this process only and uses the normal application and native guards. It requests real turns on separate synthetic sessions, observes the device fence and counts positions without reading private IDs. No shipping override.

### Regression

From the checkout with T exported, the model-free exports used the following zsh commands. The maintained copy adds local fixtures and scripts to the same tracked production tree. Neither copy has personal data, models, dependency edits or the historical observer patches. User UI overlays remain only in the original checkout. Scratch logs stayed inside T.

```sh
set -eo pipefail
T=/private/tmp/akane8f.31I2YS1Z
for tree in tracked maintained; do
    mkdir "$T/$tree"
    git archive HEAD app tests scripts pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} | tar -xf - -C "$T/$tree"
    test ! -e "$T/$tree/models"
done
cp tests/*.py "$T/maintained/tests/"
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
mkdir -p "$T/maintained/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
diff -qr "$T/maintained/app" "$T/tracked/app"
find "$T/maintained" -type l | head
git rev-parse HEAD HEAD:app
export T=/private/tmp/akane8f.31I2YS1Z py="$PWD/.venv/bin/python" PYTHONPATH=.:tests AKANE_NEXT_L2_CONCURRENT=false
for tree in tracked maintained; do
  cd "$T/$tree" || exit 1
  test ! -e models || exit 1
  "$py" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests > "$T/$tree.log" 2>&1
  echo "$tree exited $?"
  tail -16 "$T/$tree.log"
done
cd "$T/tracked"
node --test tests/*.cjs
```

- Tracked exit 0, **355 passed, 8 skipped, 215 subtests**. Node 20.12.1 exit 0, **17 passed**. Coverage includes loopback requests and delivery, runtime details, task status and UI contracts.
- Maintained initial exit 1, **1092 passed, 8 skipped, 464 subtests** and one FileNotFoundError in test_resume_guard_never_retries_a_native_failure. The fixture computes a real Qwen SHA-256 before testing that a simulated failure refuses retry. Both suites skipped the same 8 cases requiring vocabulary access.
- V1 once with a temporary model-directory symlink in T/maintained, same exports and "$py" -B "$D/vocabulary.py". **9 passed**, exit 0. The missing digest fixture plus all eight vocabulary cases, including real grammar masking, correction, history fit and recovery. CPU vocabulary only, zero native inference, no context or Metal generation. Guarded readings and four clear holder checks in [V1](V1.jsonl). This completes the tracked 363 and maintained 1101 distinct test selections across passes. The suites overlap. No result was overwritten.

### Evidence and fixture reconciliation

Ran PYTHONPATH=.:tests "$py" -B -m pytest -q --tb=short -p no:cacheprovider docs/step7s8b, then c and e separately in the tracked export. C **13 passed**, E **10 passed**, including deferred restoration. Initial B 20 passed and four failed. One needed historical JSONL references absent from that partial export. The other three used an unspecified truthy mock for owner.ready. Marked the B mock as unloaded so the original Gemma, Qwen and uncertain-holder release faults run through the intended protected path. No assertion or archived reading changed. Rechecked from the repository with the historical ledgers present. B **24 passed**.

Use these checks from the repository root with the local Git history. The verifier explicitly requires the X1 denial, zero worker draws, cancellation, shutdown and empty qualified set. It checks the original report fields, source fingerprints and V1 outcomes. An initial verifier draft expected exactly stock guard values for every case. Corrected the reducer to require the stronger preregistered +512 MiB G entry and post-weight allowances for G1/G1A/G2/S1. No measurement change.

```sh
set -eo pipefail
export PYTHONPATH=.:tests
.venv/bin/python -B docs/step7s8f/verify.py | diff - docs/step7s8f/replay.json
.venv/bin/python -B docs/step7s8f0/verify_comparison.py OUT | diff - docs/step7s8f0/output.json
for phase in b c e; do
  .venv/bin/python -B -m pytest -q -p no:cacheprovider "docs/step7s8$phase"
done
git diff --check 616e9a8..HEAD
```

Replay units are MiB and seconds. Entry is the admission event. Peak is the independent maximum of recorded RSS and Darwin physical footprint before the final no-holder sample. Weights and context are actual constructor checkpoints. VM arrays give wired, compressor occupied, then logical pages represented in MiB at 16 KiB per page. Pool arrays give entry, observed minimum and settled. Guard gap includes preflight. VM probe gap is the maximum spacing for full host samples, separate from the 100 ms process observer and 400 ms nominal guard. Missing inter-probe peaks, driver scratch and exact wired attribution are unknown. See [replay](replay.json).

After X1 and V1 verified and unlinked only the two temporary symlinks created in T, reversed the observer patch with patch -R -p1 in T/base and checked app, scripts, tests and docs/step7s8a against T/tracked by diff -qr. All matched. No symlinks remain in T. No outside process was signalled.

### Shipping defaults and closure

The sequential override in the historical recipe is one control. Verified the tracked tree a second time with the actual default requests. Same 355 passed, 8 vocabulary skips and 215 subtests. Exit 0.

```sh
export T=/private/tmp/akane8f.31I2YS1Z py="$PWD/.venv/bin/python" PYTHONPATH=.:tests
cd "$T/tracked" && test ! -e models || exit 1
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT
"$py" -B -c 'from app.config import SETTINGS as s; assert s.next_l2_concurrent and (s.next_l1_embedding, s.next_l1_outputs, s.next_l2_outputs)==("on","last","last")' || exit 1
"$py" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests > "$T/defaults.log" 2>&1
outcome=$?
tail -18 "$T/defaults.log"
exit "$outcome"
```

At 3681328 the original four Git fingerprints, 202 asset checks, 48 untouched app hashes, six owned app files against Git, 44 installed versions, model lengths and prior configuration allowlist all matched. The three new requested settings resolved to on, last, last. No settings file edited. Use git diff --check 616e9a8..HEAD for phase scope. The original unrelated working diff contains pre-existing whitespace in app/ui/static/index.html. Prior staged contents remain untouched.
