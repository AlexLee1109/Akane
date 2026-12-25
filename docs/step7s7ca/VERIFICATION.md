# 7S7C-A comparison protocol · 25 December

Frozen before development changes or fresh inference. The 24 December files at 3d9c0c9 were absent in the working tree, including the raw baseline. Use a new corpus because prior holdout exposure cannot be checked. Retain the previous promotion bar. The current request expands the earlier static-only investigation.

## Inputs and measurement

Use the 7S7C dev and held fixtures as known material, excluding the earlier interrupted moon. Run both historical seeds where originally prescribed. Use the real approval, reset, reopen and follow-up sequence for recipe. The new fresh.json supplies 18 singles and six connected conversations with four to eight messages. Total 57 + 19 scenarios, 24/76 fresh. Seed 320 is primary. Repeat bell, badge2, cake, jar, tails, menu, duo and visit at 947. Match input, seed, model, policy, roles and starting state per arm. Preserve each generated history, include failed attempts, stop a failed thread, never replay or substitute a failed reply. Cancel admitted jobs under dispatch pause after exact-source checks. Test real execution separately.

Randomize orientation per complete fresh transcript and hide labels and telemetry for scoring. Score whole scenarios 0 unusable, 1 substantial weakness, 2 ordinary or mixed, 3 good with minor weakness, 4 compelling or fully correct. Order is naturalness, fidelity, personality, spontaneity, humor, rhythm, social responsiveness, opinion, initiative, length, context, continuity, technical competence, honesty, spoken phrasing. Humor, opinion and technical apply on tagged inputs. Continuity applies on threads. Judge restraint as a form of social judgment and initiative, and honesty on all turns. Use a dash only for inapplicable dimensions. Report unweighted means × 2.5, independent holistic preference and separate repeat outcomes. Model-authored and model-scored, no human panel. Spoken scores predict phrasing from text. PCM onset is separate.

Record routes (D only stall in fresh), malformed/empty, native stops, prompt and draw counts, reuse, latency, resource events, leaks, repeated opening bigrams and whole replies within seed. Review unnecessary questions and explanations, invented perception, actions and experience, misattribution, lost details and arithmetic separately. Check 300 g with working, in-place sort and None, quoted path and three lines, fragment, $7 with bread, 124 then 120 sheets and 30 copies, choices and authors, refusal of false premises, no disclosure. Review analogous known cases, including cancellations and opt-outs. Printing requires Orchid $48, Willow $54, Iris $53, margin $5.

## Selection and stop

Use small separate known screens for context, response guidance, direct voice, nearby fixed sampling and examples. Eliminate regressions early. Freeze a finalist before fresh inference. No tuning on fresh or repeated answers. Keep the strongest single component if mixtures have no justification. Explore independent fitting benefits with bounded pressure fixtures. No production promotion on efficiency alone.

Require at least +0.30/4 naturalness, ≥16 holistic wins and ≤4 losses across 24 primary pairs, nondeclining thread naturalness, fidelity, continuity and grounding, and no material thread personality, initiative or social decline (>0.10). Technical and honesty loss at most 0.10 with no material individual regression. No new unsupported action, attribution, authorization, route, synthesis, privacy, incomplete reply, stop or transcript failures, including on repeats and known controls. Require consistent development results, protected worker correctness, no additional inference, applicable regressions passing, no resource or streaming regression. On same-route matched completions allow ≤10% increase in input, median first public delta and completion, ≤15% p95 completion (nearest rank). Report singles and threads separately. Speech requires preserved words and voice-first emission with a target gap ≤1 s. No claims about physical playback from callbacks.

Use one guarded model run at a time from an isolated tracked export, empty environment and temporary synthetic profiles. Keep concurrency off. Check both holders and guards before and after, stop on unsafe pressure, increased swap, >8 MiB pageout growth, resource refusal or uncertain release. Preserve partial ledgers. Never retry an unsafe load.

## Reproduction

Use the qualified checkout interpreter and a **new** scratch directory. From the repository root on the qualified Mac, use an empty environment to avoid user overrides. Only the export gets the model link. No service or personal storage is needed. Check available memory and both model holders before starting. Each program checks again and refuses existing output files. Inspect release before continuing. Commands show how to reproduce the completed experiments, not a request to rerun them.

```sh
P="$PWD/.venv/bin/python"
D="$PWD/docs/step7s7ca"
T=$(mktemp -d /private/tmp/akane-ca.XXXXXXXX)
mkdir "$T/live"
git archive 3d9c0c9 app | tar -xf - -C "$T/live"
ln -s "$PWD/models" "$T/live/models"
cd "$T/live"
ca_native() {
  env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$@"
}
ca_native "$D/run_evaluation.py" baseline known "$T/baseline-known.jsonl"
ca_native "$D/run_evaluation.py" placement known "$T/placement-known.jsonl"
ca_native "$D/integration.py" protected baseline "$T/baseline-protected.jsonl"
```

Use fresh instead of known for the locked comparison. Integration modes also include controlled, failure, speech and fit. For the development screens use known with `--keys` and key-seed names. Roles used crown, duet, sign, echo, hush, edit at 320 plus echo-947. Sampling and examples used laundry, quiet, badge, rain, hot, bench, pause, number, python, index, past, window, send, tiles at 320 plus rain-947. Response added edit and shift, voice added crown and shift. All screens use production transcript ordering, independent resets and only one change group per arm. The sampling vector changes together, so no attribution to one knob. Open-row resource lengths describe packaged text before experimental composition. Frame input counts are actual native positions.

Find the baseline driver at 72b8a05, screens at 88b670f and finalist at cf23f79. Observation-only revisions add guide normalization and stricter release checks. The same 7S7C run.opened, exact task checks and role-specific controls remain. Use sanitize.py on finished known ledgers before sharing. It retains the public process challenge's hash, length and opening instead of simulated internal prose. L2 evidence is final validated text only. For blind review use `python -B docs/step7s7ca/compare_ca.py blind` and score complete pairs before unmasking. Each review line gives key-seed, two 15-character scores, preference (A, B or =), two flag strings and a note. Flags and ordering are in compare_ca.py. A repeated flag counts another affected turn. Use report to reproduce results.json.

The 99-turn known review in known-flags.json is unblinded and descriptive. A question is unnecessary when it deflects a clear request or burdens a finished exchange. A rhetorical beat or genuine invitation is allowed. An unnecessary explanation retells or overdevelops an already clear point. Missing detail includes a violated exact output constraint or wrong spelling. The numerical flag on tiles-947 denotes the malformed acknowledgment “eight-three” for 83 in both arms, distinct from a wrong worker calculation. An unsupported action flag includes promising to act as well as falsely claiming completion. “My response” is a public self-label, distinct from leaking actual route tokens. Use the complete ledger for severity. Tags can overlap.

The runner reports time to first native draw, first native text and first public application delta separately. Draw latency includes prefill and sampling. Text may still need opening-marker validation. Ack time includes the decision. Speech clocks start before the server request. No-model checks use the two disposable exports from [7S7C](../step7s7c/VERIFICATION.md) with 3d9c0c9, local scripts.verify, PYTHONPATH=.:tests and the checked-out interpreter. The maintained overlay adds the local tests and scripts, historical fixtures, and a metadata-only Qwen file solely for the verifier's digest setup. Remove that fixture from the export before pytest. Reserve the real digest and vocabulary cases for guarded V1. These suites overlap.

## Completed runs

The frozen placement trial ran first on fresh, followed by current production. Neither changed between known and fresh. The 32 paired transcripts include eight repeats. [review.tsv](review.tsv) records the masked review. [results.json](results.json) discloses orientation, per-dimension denominators, thresholds met, raw and matched counts, integration results and input digests. In each paired array baseline comes first. When a route differs, baseline_observed and observed retain both unmatched attempts. The 17 ledgers contain synthetic public material. They omit native private text, audio bytes and personal data. A row marked “withheld” preserves counts for the public process challenge.

Use the [restart checks](../STEP7S7CA_RESTART.md) for offline reproduction. The phase-specific Python tests passed 19/19. They cover adverse data, frozen decisions, control stripping, TTS settings, pronunciation, word delivery, cancellation, real recorded buffer timing, approval pressure and numerical contradictions. The Web Audio fixture passed 1/1 using a fake audio context. Its cancellation and ordered scheduling checks do not establish real speaker output.

## Regression record

[Failed cases, skips and checksums](regression.txt) refer to two model-free exports of the unchanged application. The tracked test files and the larger local maintained set overlap. Each used local scripts.verify, then pytest and Node independently. Default speech was enabled. The no-model runs lacked Kokoro assets and logged ONNX load failures. Real speech was checked separately.

| Export | scripts.verify unit gate | pytest | Node |
|---|---|---|---|
| Tracked | 3 failures in 147 | 397 passed, 7 failed, 8 skipped, 215 subtests passed | 20 passed |
| Maintained | 12 failures in 800 | 1,130 passed, 19 failed, 8 skipped, 1 deselected, 611 subtests passed | 20 passed |

Both verifiers stopped at the unit gate. From the tracked export, startup without site packages, CLI help and an empty temporary session listing passed independently. The commands below describe the run in each export. Use the 7S7C export recipe with 3d9c0c9, omitting its trial. Put the digest fixture aside before maintained pytest. Run these commands individually so the failing verifier cannot skip other tests.

```sh
export PYTHONPATH=.:tests HOME="$T" PYTHONDONTWRITEBYTECODE=1
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT
"$P" -B -m scripts.verify
# Tracked
"$P" -B -m pytest -q -rfs --tb=short -p no:cacheprovider tests
"$P" -B -S -m app.ai
"$P" -B -m app.ai --help
"$P" -B -m app.ai sessions --data-dir "$T/isolated-cli" --profile 0d3f5144-99d3-4307-a321-801dd3e7bbc4
# Maintained
"$P" -B -m pytest -q -rfs --tb=short -p no:cacheprovider tests --deselect=tests/test_llama_memory_benchmark.py::LlamaMemoryBenchmarkTests::test_resume_guard_never_retries_a_native_failure
# Each export
node --test tests/*.cjs
```

Five tracked failures involve disconnect, HTTP event counts, acknowledgment or delivery. Four assertions expect one delta where the current speech path emits paced words. With AKANE_TTS=false the five passed. The other two concern a previous instruction digest (1da42ddb vs 67e3d7c8 today) and marker-only failure history. A direct probe verified an empty public reply with reply_failed for the marker. RecentDialogue omits the failed assistant from that projection, leaving a completed user entry last. That explains why checking its last entry for failure disagrees. Preserve the failure record pending a contract review.

The maintained suite also disagrees on partial and failed history, the number of preparations, oversized context and segment budgets, two phrases in the character resources and a site-free import of speech.tts requiring NumPy. Two synthetic overlap assertions failed. The separate text-only diagnostic on all three policies passed after loopback access was available. These controls isolate speech-sensitive tests but cannot validate production overlap. No suite expectation was weakened. In particular the required foreground fit failure still needs investigation.

The nine [7S8F V1](../step7s8f/vocabulary.py) checks passed in the maintained export after a guarded link to the real artifacts. They cover the eight vocabulary skips and the separately reserved digest case. V1 pressure remained 1, swap unchanged, pageout growth 5.39 MiB. Both holders were clear at exit and in a final check. Both disposable model links were removed. No forced model residency or retry after unsafe pressure.
