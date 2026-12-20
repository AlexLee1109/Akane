# 7S8G verification record

All profiles were synthetic. Local Git only. The first temporary directory did not survive the interruption. See [baseline](BASELINE.md) for the surviving printed results. No repeat baseline or 7S8F inference. The continuation used a private scratch directory T, Python 3.13.3 from the existing repository environment and separate source exports. Use the durable offline checks below to review the evidence without models. Run from the repository root.

```sh
set -eo pipefail
.venv/bin/python -B docs/step7s8g/verify.py
PYTHONPATH=. .venv/bin/python -B docs/step7s8f/verify.py | diff - docs/step7s8f/replay.json
PYTHONPATH=. .venv/bin/python -B docs/step7s8a/config.py | diff - docs/step7s8a/config.json
git diff --check 3f41412..HEAD
```

These checks passed at close. The 7S8G reducer checks sample reductions, sources of native code, prompt and response evidence, cold reopen, the expected misses and the two CPU regression ledgers. It cannot reconstruct the lost baseline raw rows. The old settings check reads only the established allowlist. The F replay uses existing ledgers only. Earlier per-candidate controls and failures are in [progress](../STEP7S8G_PROGRESS.md).

## Product exports

Final commit 393527119835065834181e182d234d8abf137f2d, app tree c935c80a36e871bb521e8cc6f83673626ce5ba29. The maintained overlay supplements test inputs only. The following reproduces the model-free workflow in a fresh directory. T during the last pass was /private/tmp/akane8g.AsHefDvA/shipping. Local ephemeral loopback permission is necessary. The full maintained pass expects the one missing file described below until the guarded supplemental step.

```sh
export T="$(mktemp -d /private/tmp/akane8g.XXXXXXXX)" py="$PWD/.venv/bin/python" PYTHONPATH=.:tests
for tree in tracked maintained; do
  mkdir "$T/$tree"
  git archive 3935271 app tests scripts pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} | tar -xf - -C "$T/$tree"
  test ! -e "$T/$tree/models" || exit 1
done
cp tests/*.py "$T/maintained/tests/"
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
mkdir -p "$T/maintained/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
diff -qr "$T/maintained/app" "$T/tracked/app"
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT
for tree in tracked maintained; do
  (cd "$T/$tree" && "$py" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests)
done
(cd "$T/tracked" && node --test tests/*.cjs)
(cd "$T/tracked" && AKANE_NEXT_L2_CONCURRENT=false "$py" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests)
```

Both exports asserted the shipping concurrent request, empty qualification set, automatic and asynchronous routing, deliberate lazy L2, execution 120, contexts 4096/2048 and on/last/last before testing. Select defaults remain protected locally. [Final summary and log hashes](regression.txt) include the missing-file exception and skipped nodes. Default tracked and sequential control each passed 370 with 215 subtests and 8 skips. Maintained passed 1,107 with 464 subtests and 8 skips. Its resume guard fixture failed while computing a real Qwen file digest in the model-free tree. Node 17 passed.

A private copy of [the existing F CPU verifier](../step7s8f/vocabulary.py) beside the maintained export used a temporary models link after the model-free pass. The copy writes a new exclusive ledger in scratch. **Do not run the original in place.** Under the full memory guard with clear holders, all eight skipped vocabulary, grammar and synthesis cases and the digest fixture passed. See [shipping-vocabulary.jsonl](shipping-vocabulary.jsonl). [vocabulary.jsonl](vocabulary.jsonl) covers the earlier c931c20 app. No weights sampled in these two passes. No outstanding test failure. The tests in test_remote_l2.py use software fixtures. No external inference host was used.

## Measurement lineage

- [benchmark.py](benchmark.py) ran with -B, PYTHONPATH=.:tests in sibling private exports. Arguments seed SIZE once per missing fixture from 3f41412, then measure SIZE from each new product candidate. Do not rerun completed measurements during restart. Seed constructs exact quote chains and real private session documents through the production validators and publisher. It bypasses iterative approval cost to isolate read scaling. A target, one session per 2,000 rows, four additional sessions carrying 20 delivered findings, one supersession, exact duplicate, planned episodes and seeded diverse names and projects exercise both approval and historical paths. Case labels refer to quote anchors. The candidate stores share files. Receipt IDs can differ from the lost base scratch.
- rank-*.json covers the first retrieval change. cache-*.json covers 742fd1d. final-*.json covers cf4c3d5 including c931c20. The last change 3935271 is an attachment eligibility check. The scale receipts have no explicit attachments. No repeated scale runs for that unchanged population. All measured positions count the superseded row. The same subject order and expected labels were fixed before selection changes.
- Cold is the first assembly on a fresh handle and process, excluding open and seed. OS page cache was uncontrolled. One cold query, then the fixed 16 questions twice at 100 and 1,000, once at 10,000 and 50,000. Only the first set scores quality. Warm includes incremental semantic filling. Median, nearest-rank p95, maximum. At 16 samples p95 equals the maximum. Components can nest. Archive time includes the current session. Sibling reads moved from source validation and history into the shared preparation, so compare end-to-end times. One concurrent reader calls get_session after the selection acquires the profile lock. Its elapsed time includes wakeup and lock polling. Peak RSS includes interpreter and OS encoder. No attribution of physical Metal pages or incremental cache-only RSS.
- [templates.py](templates.py) consumed the same 100-row fixture using the Gemma formatter before and after the first change. The c931c20 export also ran 7S5 B/D/F fitters, a component reconstruction with three segments and the Juniper conflict, and Qwen fits. [recall.py](recall.py) ran the final retrieval change on the initial synthetic questions and both role fitters for the 7S5G3 dev and held manifests. [The follow-up ledger](recall.jsonl) retains the L2 mixed-turn omission. CPU template work used guarded vocabulary-only models. No new samples were generated by these scripts.
- [N1](N1.jsonl) is closed. Registered in 4898ca1 before a single [native.py](native.py) pass on the c931c20 product. No private reasoning, model choice overrides, concurrent profile exception, guide edits, forced route or retry. Cold reopened the private JSON store after closing the application. The last lexical and attachment edits were verified deterministically. No claim of a second live model response. The live test did not measure uninterrupted service during local L2 work.
- All five temporary model symlinks were checked against the repository target and unlinked. No links remain in scratch. Final lsof for each model returned status 1 with no output. Process and TCP listener checks found no Akane, Python inference or llama service. No outside processes were signalled.

## Workspace and rollback verification

All four [original Git fingerprints](BASELINE.md) matched. 13 working app files changed since F0 intake match their committed bytes, including six from 7S8F. The other 41 match the F0 inventory. Two model lengths, 44 installed package versions, settings allowlist and F replay matched. The intake passed 202 asset checks. The old temporary manifests were unavailable at final checkout. A separate final count found 206 static files, none newer than the pre-interruption benchmark script. SHA-256 over sorted relative paths and file SHA-256 values encoded as a sorted JSON dictionary was ed4e0e0fbfe046f8f4a5098df262bf5ce867e08394297a28e4b2204f05d3a3f2. This is a closing fingerprint only.

For rollback I exported app/ai/memory from 3935271 to a new temporary directory. Reversed the seven scoped source diffs newest first, then diff -qr against the original export returned no differences. Standalone reverse checks on the final tree applied cleanly except 332153e, whose loader is shared with the later cache. A clean patch check alone does not establish independence. Observe the dependency notes in the handoff. No rollback was applied to the working tree.
