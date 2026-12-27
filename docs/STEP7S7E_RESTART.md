# 7S7E · PASS WITH LIMITATIONS

**Closed.** No experiment, running job, pending verification or implementation remains. Next action, if resuming for review, is to check the hashes and offline evidence below. Do not automatically begin 7S7F. Earlier entries in the [chronological log](step7s7e/PROGRESS.md) are historical.

[Handoff](STEP7S7E_CONVERSATIONAL_INTELLIGENCE_HANDOFF.md) · [Original request](step7s7e/ORIGINAL_REQUEST.md) · [Continuation request](step7s7e/CONTINUATION_REQUEST.md) · [Plan and rubric](step7s7e/IMPLEMENTATION_PLAN.md) · [Decisions](step7s7e/DECISIONS.md) · [Verification](step7s7e/VERIFICATION.md) · [Results](step7s7e/results.json)

## Recovery

* Main started at `402e000a4e369468d905e2720a46a166c7b49b41`. Starting app `0967b1cb480fb9a6b642adc66fb125a4e024e9e7` matches D-C `00d71b4da798fb92d6159445eb3a9fedb236e5eb`.
* Last production commit `2511db364965d01b755b3ec357ecfc8272de37c7`, app `4415ff8247bcd79cedd27210c5698f8c31816e08`. HEAD before the closing documentation commit was `7e4edc72c6c4b632629a136c59aec6fea084b55e`. Resolve the exact closure commit and current checkout from the repository root with the commands below.
* Work was direct, local and bounded. No push. Main already had 59 unpublished commits. Preserve all unrelated edits, including website and CA deletions, ignores, popup build, pyproject, B2 scratch, settings, stores, local scripts and tests. Maintained verification uses the established overlay in a disposable export.

```sh
git log -1 --format=%H -- docs/STEP7S7E_CONVERSATIONAL_INTELLIGENCE_HANDOFF.md
git rev-parse HEAD HEAD:app
git log -1 --format=%H -- app
git status --short
```

## Mission and decisions

Investigate conversational judgment, coherent character, memory, reasoning and coordination. The continuation prioritized L1 social judgment after closing synthesis and grounding. Keep private greedy routing, verified temporary suffix removal, a separate fresh public sampler, conversational priming and one ordinary generation. Gemma chooses what to say. The host enforces authorization, context capacity, provenance, persistence, resource limits and transport. No semantic host classifier, training, additional model, scripted personality or extra required draw. L3 remains persistent infrastructure.

1. E4 · `4080bee` added perspective only when opening user evidence already fits. First ownership 9/14 → 14/14 across seeds, later 8/14 → 8/14. Earlier variants displaced evidence or confused other speakers. Median opening completion 1.455 → 1.549 s.
2. E1 · `617d2d7` moved compact voice configuration into the packaged conversation guide and shared character name and design. The rendered guides match D-C. Full and compact paths have separate purposes.
3. E4 · `cc5623e` recovered one complementary original exchange under a unique strong match with a scoped follow-up cue. Live creative credit 0/14 → 10/14. Median recap completion 2.161 → 1.604 s. Earlier projections leaked a decision letter, lost credit or invented details. Remaining risks include unrelated neighbors, misattribution after a turn and one invented definite choice in eight.
4. E7 · `2511db3` preserved structured findings in Gemma delivery. Controlled strict answers 9/11 → 10/11, follow-ups 10/11 both. New loop code ran correctly. Broad changes lost a fee, proof or program semantics. Flat findings and uncertainty remain vulnerable. See [worker evidence](step7s7e/WORKERS.md).

E1–3 and E5 · [First comparison](step7s7e/SOCIAL.md) and [continuation](step7s7e/CONTINUATION.md) complete. Thread and Lead overplayed personality, First confused speakers and Portrait lost sustained continuity. One user preference favored D-C's tie joke over Portrait. Aside and Beat lost delegation, Mass and Stage confused ownership, Chat overused questions. Cast against production on 12 fresh singles and four seven-turn stories scored 4.670 vs 4.804 and 4.333 vs 4.778. Repeats of six singles and two stories favored Cast. One masked reviewer, 60 local turns each. No reproducible improvement in ordinary voice, humor, social judgment, initiative or direct reasoning. Technical 18/20 both, repeated fraction misses. Retain D-C ordinary generation.

E6 · Retain Qwen. Both designs scored 11/12 strict, including a repeat. Shorter findings lost important distinctions during synthesis. No dependable adaptive depth benefit. No further budget search. Existing constraints and private boundaries preserved.

## Verification and recovery commands

135 completed evaluation logs, four exclusions and no pending run. Production reconciled 117 memory and routing turns plus 35 D-C controls. Protected sequential workers, controlled pending and failed jobs, recovery, delivery and exact Kokoro transcript checks completed. Pytest 420 tracked and 1,166 maintained passed, all nine guarded cases passed, CLI 147 and 801, frontends 20 each, focused 54, speech 4 and failure coverage 43. One maintained remote test failed before the unchanged full rerun passed. One code delivery stopped under the pageout guard before a clean retry. Keep these observations and the three harness exclusions.

Offline from repository root, using the project venv and Git history

```sh
set -eo pipefail
PYTHONPATH=. .venv/bin/python -B docs/step7s7e/identity.py | diff -q docs/step7s7e/identity.txt -
cd docs/step7s7e
../../.venv/bin/python -B results.py | diff -q results.json -
../../.venv/bin/python -B check_release.py | diff -q reconciliation.txt -
../../.venv/bin/python -B continuation.py | diff -q continuation.txt -
../../.venv/bin/python -B ratings.py cast reveal solo solo2 arc arc2 | diff -q continuation-ratings.txt -
../../.venv/bin/python -B release_suite.py | diff -q release.txt -
../../.venv/bin/python -B code_check.py | diff -q code-check.txt -
```

For native reproduction follow [verification](step7s7e/VERIFICATION.md) at the named commits with new isolated synthetic exports and exclusive logs. On M3 Pro 18 GiB, local Metal llama_cpp 0.3.38, use Gemma 4 E4B IT QAT UD Q4_K_XL 4096/256, Qwen3.5 9B Q4_K_M 2048, protected sequential worker runs and Kokoro. Preserve lazy embeddings, last-row optimization, idle unloading and admission. Check guards and release between runs. Production warm follow-ups median first public text 0.334 s, completion 0.819 s in the continuation. No multi-day, audible latency, physical savings or simultaneous native execution claim.

To roll back in a separate clean worktree at this release run `git revert --no-edit 2511db3 cc5623e 617d2d7 4080bee`. Check `git rev-parse HEAD:app` against the starting app above. Reverse application diffs were tested in a disposable export. No database or settings migration.
