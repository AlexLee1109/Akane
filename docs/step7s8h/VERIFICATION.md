# Verification record for 7S8H

## Identity and isolation

The last code and test commit is `2724d3dd8a56c15d0ac9f836bca8eeffba2a74ca`. The app tree is `0194d397d0e0652b063a1576c711de7f05157a3f`. The [progress record](PROGRESS.md) identifies interim checkpoints. The original checkout supplied the interpreter, untracked maintained tests and scripts. All destructive tests used private, disposable profiles. No user process was stopped. Initial and final diffs of the unrelated .gitignore and pyproject.toml matched byte for byte. The initial 6,321 untracked names were preserved. Git metadata changes were scoped local commits.

## Shipping regression procedure

See [summaries and log digests](regression.txt). The following describes the two source exports. The maintained export includes local test material outside the tracked snapshot. Both application directories compared equal. The verifier script itself is local, so it was also copied into the tracked export. The temporary directory for the shipping pass was `/private/tmp/akane8h.N48LV8mg/shipping`.

```sh
export T="$(mktemp -d /private/tmp/akane8h.XXXXXXXX)" py="$PWD/.venv/bin/python" PYTHONPATH=.:tests
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT
for tree in tracked maintained; do
  mkdir "$T/$tree"
  git archive 2724d3d app tests scripts pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} | tar -xf - -C "$T/$tree"
  test ! -e "$T/$tree/models" || exit 1
done
cp scripts/verify.py "$T/tracked/scripts/"
cp tests/*.py tests/*.cjs "$T/maintained/tests/"
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
mkdir -p "$T/maintained/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
diff -qr "$T/maintained/app" "$T/tracked/app"
for tree in tracked maintained; do
  (cd "$T/$tree" && "$py" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests)
  (cd "$T/$tree" && node --test tests/*.cjs)
done
(cd "$T/tracked" && "$py" -B -m scripts.verify)
```

Loopback permitted for ephemeral HTTP fixtures. The maintained resume guard computes a file digest before testing refusal to retry a failed native attempt. Missing weights caused a FileNotFoundError in the empty export and the first maintained verifier. A separate maintained export for `scripts.verify` used only `scripts.gguf_fixture.metadata_only_gguf('qwen35')` at that digest path. It passed 792 unittest cases, no-model startup, help and empty session listing. No test source changed. The unmodified verifier against tracked tests passed 147 cases plus CLI checks with no models directory.

The eight pytest skips cover Gemma history fitting, Qwen grammar, mixed-role synthesis, retry authority, editor scope and reopened delivery. A copy of [the guarded CPU verifier](../step7s8f/vocabulary.py) ran beside the maintained directory, with a temporary models link to the real files. From maintained, `PYTHONPATH=.:tests "$py" -B "$T/vocabulary.py"` passed those eight and the actual Qwen digest case. [V1](V1.jsonl) is complete. The link was verified and unlinked. No links remain in the private scratch tree. No sampling in V1.

One ambient configuration subtest assumed a 120 s ceiling while reading implicit preferences. Its 121 s input was accepted. Isolated OFF rejects 121 and the experimental ON ceiling is 144. The tests for configured, effective and overridden state pass in isolated projects. The application does not rewrite preferences on startup.

## Desktop and performance evidence

- The [desktop observer](native.py) replaced the terminal window loop in an isolated popup export. It used the normal launcher, backend, bridge, private settings, server and application. The observer checked two entry samples, model holders, source and job identities, native device, progress and closure. It paused dispatch for the authorization check before starting the worker. Dialogues used separate synthetic sessions to keep unrelated conversation out of each request. Ledgers contain synthetic public text and numeric observations. No private reasoning text was captured.
- S1 and C1 code digests match ea4920e. The [E1 generator](endurance.py) builds the observer for afd546e. H-A H1, S1, C1 and E1 are closed. **Do not repeat them.** Verify existing observations with `.venv/bin/python -B docs/step7s8h/reduce.py S1 C1 E1` and compare against [results](results.json). Each clock starts at the corresponding observer. The reducer checks observer hashes, profile flags, sampled spans, separate native contexts, stable private sampler, authorization, outcomes, reopen, drain and holder evidence. Relative times include observer cost. No GPU kernel trace was collected.
- [Budget fixtures](budgets.json) used the local Qwen vocabulary, four synthetic answers and three limits. The private budget is fixed for that comparison. [Budget script](budgets.py) and the native sessions are separate evidence.
- [Retrieval harness](../step7s8g/benchmark.py) ran in sibling private exports on the same host with PYTHONPATH=. and bytecode disabled. Before was cde86b0, after added only the four memory modules in 89679c6. For each size, seed SIZE once then measure SIZE before and after in separate processes. Seed 701, identical source bytes, real Apple encoder, actual approval and archive validation. One cold selection then 32 warm observations at 100 and 1,000, 16 at 50,000. p95 uses nearest rank and equals maximum at 16. The contention sample starts a second reader after the lock is acquired. A single ordered comparison cannot eliminate OS cache and scheduling effects. Results and individual samples are in before-*.json and after-*.json.
- [Browser fixture](settings.cjs) used the existing cached Playwright and Chromium, all requests intercepted. `NODE_PATH=/Users/alexanderlee/.npm/_npx/e41f203b7505f1fb/node_modules node docs/step7s8h/settings.cjs`. After an initial DevTools size failure the harness omits remote fonts and large artwork. It checks the actual Settings controls at 860×560, with synthetic API results. Dimensions and keyboard outcomes are in the progress record. Desktop activation evidence comes from the real popup bridge. No live user window was driven.
