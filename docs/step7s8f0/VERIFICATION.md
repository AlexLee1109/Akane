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

## D2 · Static and recorded evidence

At repository root the following exited 0. The three test directories ran in separate processes because they use different local report modules. No changed expectations.

```sh
.venv/bin/python -B docs/step7s8f0/inspect_package.py
PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/resident_replay.py
PYTHONPATH=. .venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s8b
PYTHONPATH=. .venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s8c
PYTHONPATH=. .venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s8e/test_trials.py
```

Outputs [native.json](native.json), [resident.json](resident.json), 24/13/9 passed. [Package probe](inspect_package.py) reads normal API defaults and GGUF v3 metadata, skips values and stops at the tensor directory. Dylib hashes agree with [A](../step7s8a/inventory.txt). [Replay](resident_replay.py) calls the actual policy, with each sample as its own fresh baseline. This checks instantaneous eligibility only. The two records of the same counter at different phases need not be independent. The E recovery test ran in D1.

## D3 · Gemma-only protocol

[D3 registration](../STEP7S8F0_PROGRESS.md) and [restart](../STEP7S8F0_RESTART.md) precede load. From D1 private archive, apply only the existing observer and test listener patch, with no application patch. Used shims only inside [the observer](compare_gemma.py) process. The observer inherits A's process sampler, B's guard and release records and C's synthetic workloads. No HTTP listener launched by D3. Compiled the [page probe](file_pages.c) against local Darwin headers. It maps PROT_READ without reading or writing tensor bytes, counts MINCORE_INCORE including two partial edge pages, unmaps and closes. Measures cached file pages across the system at a point, not pages privately owned by the model. Measurement itself can perturb timing.

```sh
export T=/private/tmp/akane8f0.AtnMeDJy D="$PWD/docs/step7s8f0" py="$PWD/.venv/bin/python"
(cd "$T/base" && patch -p1 < docs/step7s8b/journey.patch)
cc -Wall -Wextra -Werror -o "$T/file_pages" "$D/file_pages.c"
ln -s "$PWD/models" "$T/base/models"
cd "$T/base"
PYTHONPATH=.:docs/step7s8c "$py" -B "$D/compare_gemma.py" LZ
```

Stop and inspect the exclusive ledger. ST uses the same command with the last argument changed to ST, only after a successful LZ and a separate registration. No retry loop. Do not repeat completed IDs.

Both LZ and ST exited 0 on 44e666b. [LZ](LZ.jsonl) and [ST](ST.jsonl) have one Gemma construction each, one verified release each, one Python thread at no_holders, empty owner and scheduler state, seven clean holder checks per arm and no denied or missing probes. D3 results and answers appear in [comparison.json](comparison.json). `PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_comparison.py` independently replays all 65 policy decisions with the registered limits, checks phases, allocation logs, digests against C, stops, answers and terminal markers. It matched the saved result byte for byte on resume. Device initialization reported MTL0 M3 Pro, shared buffers and residency sets, recommended working set 14,302.25 decimal MB. Aggregate process peaks use recorded checkpoints and interval poll peaks.

Resume checks at 12:10 UTC matched all four baseline fingerprints outside F0, 202 local asset checks, 54 app digests, model lengths, package versions and A settings. Process and TCP names showed no diagnostic service. Each GGUF lsof returned 1 empty. No interrupted execution to relaunch.

## D4 · Gemma only, after resumption

At 320afbf in the same private archive after [registration](../STEP7S8F0_PROGRESS.md), with the variables above, ran once.

```sh
cd "$T/base"
PYTHONPATH=.:docs/step7s8c "$py" -B "$D/output_probe.py" OUT
```

[Observer](output_probe.py) pins D3 source, sets the installed context field before construction and records logits flags. [OUT](OUT.jsonl) exit 0, 158 lines. 33 guards, seven clear holder checks, five stops, 43 batch calls, single release, drained, no_holders, complete. The following two offline comparisons from root reproduced [D3](comparison.json) and [D4](output.json) byte for byte. They include all 98 policy checks, compare digests against C and verify sampled and evaluated counts plus exact synthetic public answers against ST. No claim of general numerical equivalence.

```sh
set -o pipefail
PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_comparison.py | diff - docs/step7s8f0/comparison.json
PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_comparison.py OUT | diff - docs/step7s8f0/output.json
```

At 12:15 UTC the process and TCP listener inspection found no related service or observer. Both GGUFs returned empty lsof status 1. No kill, cache purge or model file operation was needed to release either owner.

D4 postprocessing at 320afbf inspected construction_end lines for ST, LZ, OUT, C G and Q controls. Summed separately by CPU_Mapped, MTL0_Mapped and device allocation label. Computed service gaps directly from B and EM release and construction_end timestamps. Rechecked all workspace fingerprints at 12:40. In the private archive only, reversed journey.patch with patch -R -p1. Both modified files compared byte-for-byte equal to git show 246f046 versions. Detached only the temporary models symlink after verifying its target. No native work outstanding.

## F0-3 · Offline closure

At 9229e42 on resume, Git showed the six F0 checkpoints and the two new in-progress roadmap and prompt documents. The tracked app tree, staged and working binary diff digests, NUL-delimited untracked inventory, collapsed ignored inventory, 54 working application file hashes, 202 earlier assets, 44 installed distribution versions, model lengths and allowlisted settings matched intake. No local model service, new listener from the tests, live observer or model holder. Both lsof checks returned status 1 with empty output.

```sh
PYTHONPATH=. .venv/bin/python -B docs/step7s8f0/verify_audit.py
git diff --check 246f046..HEAD -- docs/STEP7S8F0_*.md docs/step7s8f0
git diff --name-status 246f046..HEAD
git rev-parse HEAD HEAD:app
```

[Offline checker](verify_audit.py) ran at the audit's application revision. All 12 Markdown documents, local links and fragments, 15 numbered answers, 15 findings with 17 fields, six classes and local source line bounds passed. GitHub URL pins checked syntactically. No automated assertion of remote content equality. Resident, D3 and D4 reductions reproduced byte for byte with the actual policy. 3 of 5 possible entries, 98 guard decisions, three ordered releases and terminal sequences, 44 mapped G Metal ranges per arm, 1,477.46875 MiB file-range difference, B and EM minimum service gaps 71.763 and 62.138 s. The check neither runs a model nor asserts the paired outcome.

D1 + D2 test totals are 142 tests passed, 32 subtests passed and two skips across separate selections. The native cases are observations, excluded from the test count. Full maintained regression, private GUI, paired service, new Qwen generation and sustained use were outside this documentation change.

At handoff eed3e08, git diff --check from 246f046 was clean. Exactly 28 new F0 files, all under docs. At 13:44 UTC both lsof model queries were empty with status 1. No active diagnostic, model service or corresponding TCP listener. No process control. Baseline fingerprints and counts are in the final [restart entry](../STEP7S8F0_RESTART.md). The closure commit changes only verification, restart and progress.

A separate unscoped git diff --check reported pre-existing trailing whitespace in app/ui/static/index.html lines 11–13. The working and staged binary diff digests match intake. Left that unrelated UI work untouched. Scoped F0 whitespace and committed-range checks passed.
