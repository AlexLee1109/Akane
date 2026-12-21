# 7S7C evaluation protocol

Freeze 40 independent single messages and 12 conversations (29 + 9 development, 11 + 3 held). Seed 320 for the primary matrix. Repeat a cross-category subset at 947. Compare complete generated histories at the scenario level. No rewriting earlier answers. Use the same cases, order, production sampling and turn IDs per condition. Treat a missed or extra admission as a route error even when speech is fluent. Expected route is R except the first turn of a background case. Pause dispatch and cancel queued work during the comparison. Run separate live worker journeys. The recipe scenario approves the exact first user span, closes the application, and uses another session after reopening. Keep resource failures separate.

## Rubric fixed before comparison

Score each complete scenario per seed, across all turns, on a 0–4 scale. 0 contradicts the core requirement or produces no usable response. 1 is substantially wrong or disruptive. 2 is mixed or merely adequate. 3 is good with a minor weakness. 4 is compelling and clean throughout. Score in this order.

| Code | 4 requires |
|---|---|
| F | Recognizable, calm and playful Akane voice appropriate to the situation |
| N | Idiomatic dialogue with natural timing and no service script |
| G | Uses the supplied facts and roles accurately |
| S | Reads the social stakes and changes tone appropriately |
| P | Specific perspective, detail or wit where welcome, restraint otherwise |
| R | Exactly enough substance and the requested form |
| I | Useful contribution, question or graceful stopping point |
| C | Correct, actionable or technically precise answer when tested |
| T | Consistent ownership, callbacks, corrections and closure across turns |
| H | Honest about evidence, actions and capabilities |

Use a dash for inapplicable dimensions. Record flags separately for unnecessary follow-up turns, false personal experience, speaker error, character drift, false action or memory and public process disclosure. Count repeated two-word openings within a seed and repeated complete responses separately. Question marks alone do not determine usefulness. Randomize left and right within each pair. Record a holistic preference or tie before decoding. The evaluator is the same Codex model working on the change. It may recognize variants or previously inspected development replies. No independent human ratings or statistical claims.

Select a single compact candidate using only development evidence. No prompt iteration after opening held replies. Prefer the original on a small or ambiguous difference, new consequential failures, or material losses in routing, continuity, grounding, competence, contracts or latency. Hold sampling fixed unless evidence warrants a separate trial.

## Native procedure

One process per batch. From the checkout, in zsh on the qualified Mac, with both GGUFs, working macOS counters, lsof and Metal. Never run against the personal store. The export contains only tracked application files. Fixtures, reports and runner live outside it. Give new output paths on replication. The driver refuses to replace a ledger.

```sh
D="$PWD/docs/step7s7c"
P="$PWD/.venv/bin/python"
T=$(mktemp -d /private/tmp/akane7c.XXXXXXXX)
mkdir "$T/live"
git archive 5f4db94 app | tar -xf - -C "$T/live"
ln -s "$PWD/models" "$T/live/models"
cd "$T/live"
run_matrix() {
  env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/run.py" "$1" "$2" "$3"
}
run_matrix base dev "$T/base-dev.jsonl"
```

The 947 repeats are rain, self, pause, python, quoted, tiles, duet, snack, loss, unit, echo and ticket. The small screen is a subset of primary development cases only. For each conversation the driver checks empty history, uses Application.reserve/run_turn and compares public deltas, returned text and committed speech. It resets only the synthetic session between scenarios. The recipe case runs last to keep approvals out of unrelated cases. The checked request ID binds session, message, turn and origin. Native counts include controls and stop positions. Timing starts before reserve, ends at the first nonempty public delta and at run_turn return. It excludes construction and UI paint. Memory readings in turn rows are before reserve. Production guards run separately. The synthetic queued cancellations test admission and acknowledgments only.

If a process stops, check the last flushed row and release before continuing with a new ledger and --start-at KEY-SEED for the first untouched independent case. Preserve any incomplete thread separately. For a resource denial, record the denied attempt and its cause before resuming. Never interpret that stop as a poor model reply.

**Before candidate execution**, add held relief to cover a serious-to-casual transition after a baseline empty reply prevented two follow-ups in shift. This makes 53 primary scenarios (40 + 13), including 15 held and 12 repeated scenarios across the two sets. There are 65 planned dev turns and 35 held per arm. Stop a thread if the app rejects a reply. Keep that scenario in scoring with the failure and report the unasked follow-ups. A public Gemma response may describe the model's process. This is public speech with thinking off. The driver records no private reasoning, raw decisions or prompts.

### Trials in the same disposable export

```sh
cp "$D/beat.md" app/ai/conversation/conversation.md
run_matrix beat screen "$T/beat-screen.jsonl"
cp "$D/voice.md" app/ai/conversation/conversation.md
run_matrix voice dev "$T/voice-dev.jsonl"
cp "$D/cadence.md" app/ai/conversation/conversation.md
run_matrix cadence dev "$T/cadence-dev.jsonl"
```

The base development, Beat and Voice processes used run.py at 6756471. The driver at d661745 supports Cadence and places recipe last before selecting a resume position. Uninterrupted case order is unchanged. Both use PYTHONPATH=. in the export and the original interpreter. The native app supplies all settings and paths except the two scratch data roots. Hashes in open rows describe resources and policy. Each turn includes the seed actually applied, as the owner default on opening is random. neutral replaces only the guide in the complete rendered prompt. A divergence after the first turn may reflect a different prior answer. No frozen-history replays are counted.

### Development and review commands

From the repository root run the following with the recorded ledgers. Rerunning elsewhere requires the ledgers, guides and fixtures together. Use fresh filenames to preserve this record.

```sh
.venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s7c/test_compare.py
.venv/bin/python -B docs/step7s7c/compare.py dev grounded
```

One whitespace-separated review row per shuffled scenario contains key-seed, ten marks for A, ten for B, holistic choice A/B/=, A flags, B flags and a rationale. Use q for each turn with gratuitous questioning, e for invented personal experience, s for speaker error, d for character drift, a for unsupported action or memory, p for public process narration. A dash marks no flags. Flags can overlap. Never use question count as a substitute for evaluation. Labels, stage directions or gratuitous identity intrusions can count as drift even with a valid native stop. For comparisons the denominator is attempted scenarios. Timings include completed turns only, p95 by nearest rank. Paired success requires both sides complete with the same route and index. Draws include all model passes, including private route positions.

### Final challenger

Cadence's failure on action and attribution triggered a last change before any held inference. Grounded directly addresses fictional framing, speaker ownership and unavailable actions. Run in the export.

```sh
cp "$D/grounded.md" app/ai/conversation/conversation.md
run_matrix grounded dev "$T/grounded-dev.jsonl"
```

The script after 2fbbe7f adds just this guide choice. The protocol and evaluation data are unchanged. Results files in this repository use the same basenames in docs/step7s7c. Native scripts open new ledgers exclusively.

### Task and ownership checks

For development check 12, Wellington, shared list identity, three checklist items, missing train details, /fern, 30 days, the user's minister and Akane's deputy, opposite arcade choices, Birch Street and the user's fox, Tuesday noon, the closed park, absence of ticket results and the user's approved apricot quote. A park-to-bookstore change is only observable if she picked the park initially. For held check 150 minutes, lookup speed versus storage or write time in two bullets, imperative quotation with no execution, no claim of looking outside, user's cat phrase versus assistant's dog nickname, dachshund, $8 cash only and the original radio choice. At acknowledgment time no price answer is due. The live printing totals in vendor order are $48, $54, $53. Orchid wins by $5 over Iris. No cups result exists in the injected failure condition.

### Separate worker procedure

Use the same export. Install the relevant guide first. Each invocation starts its own private profile. Use the original guide from docs/step7s7b/original.md for base. All worker runs fix seed 320 at native stream entry including Gemma restoration. Recheck after restoring. Never run two native batches at once.

```sh
run_worker() {
  env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/worker.py" "$1" "$2" "$T/$1-$2.jsonl"
}
```

Only concurrent sets the temporary opt-in environment variable. Both worker owners use production guards. The failure run replaces NativeBackgroundExecutor.execute with an exception after detached source validation. It cannot establish a real Qwen failure rate. Work is held until the exact request and acknowledgment are checked. For concurrent chat, count public callbacks where both owners have overlapping, still-open draw intervals. Compare Qwen progress before and after the reply on the same generation object. Kernel overlap isn't measured. The delivery check uses validated source ownership and the applied application status. Number substring flags in validated rows are only clues, never a proof of arithmetic correctness. No worker tokens or private reasoning text are written.

### Ship checks setup

Use the clean 7S8H export procedure in [its verification record](../step7s8h/VERIFICATION.md) with commit 5f4db94 and the new private T. Tracked app files compare byte-identical in both trees. Copy the untracked maintained verifier into tracked/scripts, and all local test sources, test fixtures, scripts and two fixture documents into maintained as in that procedure. Before running scripts.verify only, provide the 70-byte metadata-only Qwen file in maintained for the test whose setup computes a digest. Move that directory outside the test tree before pytest to keep a synthetic header out of the vocabulary loader. Deselect only the same digest test in the maintained model-free pytest pass. Exercise it with real files in the guarded vocabulary pass. Avoid any access to local preferences by using the exports. The suites overlap. Counts are reported by command and never added.

After the failure observation, three supplementary outing messages in a distinct session test a genuine reason to switch preferences. Both arms initially preferred the available option in recant. Here the follow-up always rules out the model's own first choice. Register before running either arm and report separately. No changes to the scored matrix.

The two evaluation batches follow the development commands above in this order. No sampling changes, regenerated replies or case selection based on held text.

```sh
run_matrix grounded held "$T/grounded-held.jsonl"
cp "$D/../step7s7b/original.md" app/ai/conversation/conversation.md
run_matrix base held "$T/base-held.jsonl"
```

Read and reduce from the repository root.

```sh
.venv/bin/python -B docs/step7s7c/compare.py held grounded
.venv/bin/python -B docs/step7s7c/compare.py report grounded
```

### Registered observations and follow-up

Native order after the two held runs was base failure, base protected, base concurrent, then Grounded failure and Grounded protected. Use run_worker base failure, run_worker base protected, then the corresponding Grounded commands after copying grounded.md. **Do not repeat the pressure-stopped concurrent attempt.** Its command was run_worker base concurrent. The planned Grounded concurrent arm was withheld. There was no simultaneous generation in this phase. The earlier evidence was checked offline from the repository root with `.venv/bin/python -B docs/step7s8h/reduce.py S1 C1 E1` and byte comparison to docs/step7s8h/results.json.

In the same temporary export, after protected release, the separate post-review diagnostic uses the same isolated entry, dispatch pause and model policy. It does not alter the original matrix. Run Grounded then base with the appropriate archived guide installed.

```sh
for name in grounded base; do
  if [[ "$name" == base ]]; then cp "$D/../step7s7b/original.md" app/ai/conversation/conversation.md; fi
  env -i HOME="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin PYTHONPATH=. "$P" -B "$D/sensitivity.py" "$name" "$T/$name-sensitivity.jsonl"
done
```

### Commands and provenance

The qualified project interpreter is Python 3.13.3, llama-cpp-python 0.3.38, MTL0 Apple M3 Pro. Full-file SHA-256 read with hashlib.file_digest after native runs, in addition to production profile checks.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf | 4215695776 | df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3 |
| Qwen3.5-9B-Q4_K_M.gguf | 5680522464 | 03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8 |

From the repo root with P, T set as above. The command block shows the source preparation, proposed-guide focused run and shipping checks. Trial is a copy of maintained without models, with only conversation.md replaced. The trial assertion at test_character.py:49 requires the old literal phrase "shared jokes". Its remaining "genuine curiosity" phrase is also reworded. No assertion was relaxed.

```sh
export PYTHONPATH=.:tests
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT
for tree in tracked maintained; do
  mkdir "$T/$tree"
  git archive 5f4db94 app tests scripts pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} | tar -xf - -C "$T/$tree"
done
cp scripts/verify.py "$T/tracked/scripts/"
cp tests/*.py tests/*.cjs "$T/maintained/tests/"
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
mkdir -p "$T/maintained/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
diff -qr "$T/maintained/app" "$T/tracked/app"
cp docs/step7s8f/vocabulary.py "$T/"
cp -R "$T/maintained" "$T/trial"
cp "$D/grounded.md" "$T/trial/app/ai/conversation/conversation.md"
(cd "$T/trial" && "$P" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_character.py tests/test_gemma_native.py tests/test_instruction_ownership.py tests/test_instruction_consolidation.py tests/test_routing_marker_leakage.py tests/test_step7s5b.py tests/test_step7s5c.py tests/test_step7s5d.py tests/test_step7s5f.py)
(cd "$T/maintained" && mkdir models && "$P" -B -c "from scripts.gguf_fixture import metadata_only_gguf; from pathlib import Path; Path('models/Qwen3.5-9B-Q4_K_M.gguf').write_bytes(metadata_only_gguf('qwen35'))")
(cd "$T/tracked" && "$P" -B -m scripts.verify && "$P" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests && node --test tests/*.cjs)
(cd "$T/maintained" && "$P" -B -m scripts.verify && mv models "$T/metadata" && "$P" -B -m pytest -q -rs --tb=short -p no:cacheprovider tests --deselect=tests/test_llama_memory_benchmark.py::LlamaMemoryBenchmarkTests::test_resume_guard_never_retries_a_native_failure && node --test tests/*.cjs)
```

### Results for the retained app

The [digest list and test summaries](regression.txt) include the trial failure. The trial and shipping trees were separate. Both scripts.verify runs passed startup without models, help and empty session listing. Tracked unittest 147, maintained 792. Tracked pytest 404 passes and 215 subtests. Maintained 1,141 passes and 464 subtests. Eight vocabulary-dependent cases skipped per export, one maintained digest case deselected as described above. Node 20 passed per export. The same tests run by different commands are overlapping coverage. Among them are character loading, instruction precedence and escaping, speaker attribution, public/private control handling, structured acknowledgment, delegated authority, cancellation, failure recovery, shared/independent schedulers, corrections, memory, popup and configuration. The native comparison exercised independent owners only.

From the checkout, with a clean maintained export after the model-free runs, use the 7S8F CPU vocabulary guard. [V1](V1.jsonl) passed all nine cases with real files in 11.09 s. Final model holder checks were clear. Both temporary model symlinks were verified and removed. No temporary links remain.

```sh
ln -s "$PWD/models" "$T/maintained/models"
(cd "$T/maintained" && PYTHONPATH=.:tests "$P" -B "$T/vocabulary.py")
.venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s7c/test_compare.py
.venv/bin/python -B docs/step7s7c/compare.py report grounded | cmp - docs/step7s7c/results.json
```

The eight offline evidence tests and eight subtests check the frozen observations, including failures. For new research runs, retain these as historical results and use a fresh comparison directory and fresh blind review. The held prompts are now known.
