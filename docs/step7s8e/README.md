# 7S8E evidence

Start with the [handoff](../STEP7S8E_NATIVE_EXECUTION_HANDOFF.md), [restart log](../STEP7S8E_RESTART.md) and [trial matrix](experiment-matrix.json). All weighted tests are finished. Use the checked-in results. No model load, live profile, macOS host probe or online service is needed to inspect them.

## Offline checks

From the Akane repository root with the existing virtual environment

```sh
py="$PWD/.venv/bin/python"
"$py" -B docs/step7s8e/report.py B GI EC EM GT G0 GA Q0 QA
PYTHONPATH=. "$py" -B -m pytest -q -p no:cacheprovider docs/step7s8e
PYTHONPATH=. "$py" -B -m pytest -q -p no:cacheprovider docs/step7s8c
```

[Report](report.py) uses [C's reducer](../step7s8c/report.py). The B ledger predates the effective-shape event, so the report identifies each owner from its architecture and leaves the live shape blank. Output per owner gives shape, Metal and CPU compute, attention, recurrent state, rotations, native load and close, entry margin, host decline, minimum reserve margin, OS percentage, maximum pressure, swap and pageout growth, maximum check gap and peak RSS/footprint. The line after the turns lists entry pool, minimum pool, guarded load, full restore and reclamation observations as elapsed seconds from close, pool MiB and constructor active. Each turn shows label, rendered/evaluated/reused positions, Python eval seconds, backend prompt rate, Akane decode rate, first draw, interaction delta when applicable, generation seconds, sampled positions, termination and abbreviated screen answer. Integrated HTTP times and public answers are in the turn summary. See [A definitions](../step7s8a/README.md#ledger-conventions), [B protocol](../step7s8b/README.md) and [C numerical method](../step7s8c/README.md).

The [evidence tests](test_trials.py) check the original B user digest, route, acknowledgment and worker prompt identity, native settings, policy replay, boundaries, release order, task consumption and reopen. Two tests require preservation of observed failures. A passing evidence suite does not qualify those journeys. The [deferred recovery test](test_recovery.py) uses the repository's lazy duplex fixture, synthetic models, mocked holder checks and clock, actual application, scheduler and temporary JSON store. It injects the two denied GI readings and later recovered observation. The worker starts with a synthetic normal pool and matching paging counters. The timing exercise holds or reuses recorded conditions at later simulated deadlines. It makes no claim about future host conditions.

## Provenance

| Record | Run snapshot | Workload and outcome |
| --- | --- | --- |
| [EC](EC.jsonl) | 97cf251 | Stock application. Unforced automatic B task. Guard cancelled the first worker draw. Fresh foreground restoration and direct follow-up succeeded. |
| [Initial screen](preflight.json) / [user recheck](recheck.json) | ef5b9ac / 091bc6e | Two separate no-load decisions. First blocked. Explicitly requested second check passed unchanged criteria. |
| [EM](EM.jsonl) | 091bc6e | Private application copy with the [C diagnostic patch](../step7s8c/diagnostic-only.patch). Same journey. Public synthesis incorrect despite one completed delivery. |
| [GT](GT.jsonl) | d2c9a71 | Stock Gemma with only the two thread arguments changed in the observer. C G0 matched subset, shorter owner lifetime. |
| [B](../step7s8b/measurements.jsonl) / [GI](../step7s8c/GI.jsonl) | prior controls | Successful stock and prior pressure-cancelled smaller graph. Neither was repeated as a replacement for its result. |

[Inventory](inventory.json) comes from `PYTHONPATH=. .venv/bin/python -B docs/step7s8e/inventory.py`. Only model metadata and sizes were checked against the [previous inventory](../step7s8a/inventory.txt) and B, with library hashes in E. The [eligibility probe](check_start.py) creates its output exclusively. The 11000 MiB diagnostic screen was set before trials and is independent of production policy. During each actual trial, the full production preflight, holder and admission checks still applied. GT increased the Gemma estimate and remaining post-weight allowance by 512 MiB at their respective checks.

[Runner](run.py) uses the A observer with [B's patch](../step7s8b/journey.patch) in a clean linked export. It removes B's asynchronous probes at generation start, first draw and generation end as in C. All production guards remain. The listener waits up to 25 seconds for startup in the harness. No change to model deadlines. The runner records the actual export file hashes and native getters. For EC and EM the observer never overrides native constructor arguments. GT changes only thread counts through the same checkpoint wrapper. The screen uses [C workloads](../step7s8c/workloads.py) and the isolated caller lease. No private generation text or sampled private token IDs were exported.

Synthetic stores use a unique directory per ID. Only the test process selected protected sequential mode. Each ledger is created exclusively and flushed for each event. See the restart record for exact commands and checkpoints. Never reuse an ID, reinstall the candidate in production or resume from a terminal observation. In a new authorized investigation use a new scratch directory, fresh export, new output paths and fresh admission. The original T exports have already been restored.

## Engineering verification

[Verification record](verification.txt). Fresh tracked and maintained copies matched A before instrumentation. For deterministic tests the original test listener was in place. The finalist used the private patch reproduced with `patch -p1 < docs/step7s8c/diagnostic-only.patch` inside a duplicate export. The earlier [overlay procedure](../step7s8a/README.md#regression-provenance) describes the local maintained fixtures.

With `py` set as above and `export AKANE_NEXT_L2_CONCURRENT=false`, collect with `"$py" -B -m pytest -q --collect-only tests` in each baseline export. In zsh from the tracked export run

```sh
"$py" -B -m pytest -q tests/test_{native,lazy_duplex,independent_runtime,async_delegation,automatic_finding_delivery,step7s5g3,step7s6c,step7s6d,step7s6e,step7s6f}.py
node --test tests/*.cjs
```

The finalist used the same Python list plus tests/test_step7s8c.py. In the maintained export

```sh
"$py" -B -m pytest -q tests/test_{config,startup,scheduler,autodelegation,automatic_context,cancellation,continuity,compaction,incremental_compaction}.py
```

Full prior results and byte references are in [A regression](../step7s8a/regression.txt). The application and test sources did not change. The A reference comparison was rerun against the original retained files. No regeneration of production expectations.
