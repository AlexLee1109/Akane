# Verification · 7S8F0

## Artifact and D1

Entry [inventory](inventory.json) at 246f046. Repository Python 3.13.3. Git archive of the tracked product. Working UI overlay inspected separately. The following commands describe the executed selection. T was the private directory in [restart](../STEP7S8F0_RESTART.md).

```sh
export py="$PWD/.venv/bin/python" T=/private/tmp/akane8f0.AtnMeDJy
mkdir "$T/base"
git archive 246f046 app tests scripts pyproject.toml docs/step7s8{a,b,c,e} | tar -xf - -C "$T/base"
export AKANE_NEXT_L2_CONCURRENT=false PYTHONPATH=.:tests
cd "$T/base"
"$py" -B -m pytest -q -p no:cacheprovider -x tests/test_{lazy_duplex,native,automatic_finding_delivery,step7s6d,step7s6f}.py docs/step7s8e/test_recovery.py
```

First execution stopped at 41 passed + 11 subtests, 1 failure. EPERM binding the fixture's ephemeral loopback port (tests/companion_http.py:24, test_lazy_duplex.py:990). Same selection with local bind permission exited 0, **96 passed, 32 subtests passed, 2 skipped** in 3.71 s. The parameterized test at tests/test_automatic_finding_delivery.py:386–395 needs local Gemma vocabulary. We kept the export model-free. Fake native owners and scripted memory, real application, queues, scoped temporary JSON and loopback where used. The fixture explicitly selects overlap or sequential operation. No live Metal inference, memory savings or end-user answer quality inferred. Earlier broader references and their limits are in [architecture](ARCHITECTURE_MAP.md).
