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
