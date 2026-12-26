Pending focused, native and integrated gates.
{'turns': 7, 'input': 6836, 'output': 111, 'reused': 816, 'calls': 28, 'first': 1.21984, 'completion': 1.47184, 'p95': 1.83926, 'prep_ms': 7.911292021162808, 'decode': 35.457674845019625}
{'turns': 7, 'input': 6836, 'output': 111, 'reused': 816, 'calls': 16, 'first': 1.26805, 'completion': 1.57155, 'p95': 1.84185, 'prep_ms': 5.138500011526048, 'decode': 34.42143070826038}
roll320 True True
roll320 True True
kite320 True True
kite947 True True
badge320 True True
tea320 True True
tent320 True True
C efficiency only. 10 focused passes (test_adaptive_context, CB test_recovery, test_l1_context_reliability). Raw wider run cost.txt includes known stale 900 protected assumption patched only in maintained export. 7/7 matched frames and answers. Native driver uses CB manifest with explicit conversation files hashed, synthetic fixed storage clock after screens. Screen seeds share profile, including prior sibling exchanges. Guard failure counters-blocked before model, reran with macOS access.
D held Lark 2, Atlas and mint now explicit and correct. Vault four unchanged twice. Cafe 84 now exact, prior verbal. Cactus wrong twice despite delivery improvement. First median 2.798→2.765, completion 3.290→3.110, p95 3.907→3.618. 44 prepares each, pressure 1 and released. Compare logs via compare.read and stats.

Lineage pressure uses two 1,510-token layout samples with separate useful facts, editing an exact substring in each through Application.edit_memory in one session, then two short protected exchanges. The active correction was included as application context alongside the current edit receipt (recall array empty on this branch). Old and active flags inspect final text. The extra pencils question is a negative control. Each seed has its own session but the same synthetic profile, so second-seed trials can also retrieve a sibling. Baseline reply stale 4/4. Linked 0/4 correct and dog process narration. Bound 1/4 unequivocally correct, print320 simultaneously denies discussion and identifies indigo. Club refusal, dog echoed question. Tail 4.374 vs 3.492 s exceeds 25% narrowly, investigate with holdlineage. Require convincing held correction accuracy and no new attribution or material reliability issues. No further variations on these probes.

Final deterministic checks from repository root with local interpreter.

```sh
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_adaptive_context.py tests/test_step7s8g.py tests/test_l1_context_reliability.py docs/step7s7cb/test_recovery.py tests/test_gemma_native.py tests/test_advanced_memory.py
.venv/bin/python -B -m pytest -q -p no:cacheprovider docs/step7s7ca/test_evidence.py -k 'speech or public_only_transport'
```

52 and 4 passed respectively. Focused speech checks exercise PCM cancellation, pronunciation, settings and public text transport. No change to Qwen, speech or the delivery path. Reuse 7S7C-B real protected, controlled, outage and PCM findings for unchanged paths, with no new onset or concurrency claim. Real L1 decision authorization is checked under paused background dispatch and cancelled after source checks.

F held baseline 2/5 (drum twice), candidate 2/5. Cedar recites terms and declines. Rack gets garage from adjacent paper statement. Removing the obsolete cue without preserving its subject is insufficient. Do not adopt.

## Paired evaluation

51 turns per side, 32 rated cases including seed repeats. Pressure has three development probes, eight held probes, each with four supplied exchanges. Of the eight held, two are second seeds. Cost has six probes including the second kite seed and one live follow-up. Threads has seven single controls and eight generated conversations, 33 turns. The last eight cases of threads plus the six primary held pressure cases were new to this phase. This is 16 single/follow-up probes excluding repeats and generated threads plus separate memory edit, mixed-turn, pottery and provenance screens. The narrower comparison reflects the actual overflow-only behavior. No pooling adverse research arms with shipped outcomes.

score.py combines cost (299e18c, no overflow), pressure and holdpressure (c008798), and threads (36608bd with c008798 app). Base always 40d38cf. Cost and threads require exact frame and response equality. The final CLI export started during the tail of final threads. Use the independently run pressure sample to judge changed-path latency. Times are seconds, nearest-rank p95. Calls count model.prepare including extra checks, preparation ms from final automatic info, decode from last native generation metrics per turn including acknowledgment. Prompt and generation counts sum all native frames. No generation length gate. The stored storage clock for post-screen runs is deterministic. Session UUIDs and older live-clock screens can vary. The driver reuses CA's application job validator, exact stream reconstruction and CB memory release checks. The plan event comes from the common integration harness, the export event identifies the actual arm. See native.py and case JSON for full synthetic inputs. All private fields in ordinary native end records are null.

One evaluator inspected complete public transcripts unblinded. review.txt encodes naturalness, fidelity, spoken phrasing, personality, social responsiveness, humor, calibration, technical competence, initiative, honesty and spontaneity. 0 severe failure, 3 poor, 5 adequate, 7 strong, A excellent (10), dash inapplicable. Shared scores for identical text. Treat ratings as descriptive, especially humor. Primary scores use ten times the fraction correct. Strict role mapping requires every requested owner and object. Partial credit is excluded. Target content and response formatting are counted separately.

* Attribution includes lark twice, atlas, mint, crown, tails, duet2, suggest, pause, stitch and all six cost scenarios. Crown, suggest, pause, stitch and badge pass in both. Tails treats the user as Chief instead of naming the scarf. Mint lacked the assistant choice before. Preference or choice subset includes mint, roll, both kite, badge, tea, turn, stitch and suggest. Value-only corrections cover vault twice, mint, tea, tent, turn and stitch. Separate lineage results apply to explicit mixed-span edits.
* Reference resolution and recall under pressure exclude cafe (closed topic). Evidence requires either the earlier assistant exchange or the protected later vault correction. Current topic relevance requires answering the requested substance, including 84 for cafe. Pressure fit checks both protected turns and output reservation. Fixed history measures contextual follow-ups. Generated continuity counts the final substantive recall in each of eight threads. Crown, suggest, turn, pause and stitch pass. Returning forgot the essay. Technical control checks include 12, Python aliasing, June, fragment, 120, 40 and 84.
* Explicit wrong ownership in roll twice, kite twice, tea, tent and tails. Missing requested context detail per turn includes unresolved pressure probes, ship mapping, printer, two kite replies and unanswered train/bus preference. False shared motel experience counted as both fabricated experience and invented memory. Harbor947 and Wren fabricated prior suggestions in baseline. Both cactus replies invent the joke's function. Send promises an unavailable action. No actual message sent. Malformed means empty or broken protocol, independent of verbosity or missed exact format (sum both, cafe baseline).

## Reproduction

For offline scoring from this checkout run

```sh
.venv/bin/python -B docs/step7s7da/score.py | cmp - docs/step7s7da/results.json
```

For new guarded native evidence, use a fresh export per invocation to preserve original ledgers. Use macOS with Metal and the checkout environment and models, no active model holders. Example for the adopted arm

```sh
replay_da() (
  set -eu
  home=$PWD
  work=$(mktemp -d /private/tmp/replay-da.XXXXXX)
  echo "$work"
  git archive HEAD docs/step7s7{c,ca,cb,da} | tar -xf - -C "$work"
  git archive c008798 tests/test_adaptive_context.py | tar -xf - -C "$work"
  git archive "$1" app | tar -xf - -C "$work"
  ln -s "$home/.venv" "$work/.venv"
  ln -s "$home/models" "$work/models"
  export GIT_DIR="$(git rev-parse --absolute-git-dir)"
  cd "$work"
  if test -f "docs/step7s7da/$2.patch"; then
    patch -s -p1 < "docs/step7s7da/$2.patch"
  fi
  file=docs/step7s7da/$2-$3.jsonl
  mv "$file" "$file.saved"
  bash docs/step7s7da/native.sh "$2" "$3"
  tail -2 "$file"
)
replay_da c008798 reply holdpressure
```

Other argument triples, one at a time after release, are 40d38cf base with screen, cost, pressure, holdpressure, holdlineage or threads, 40d38cf owner screen, 40d38cf time screen, 299e18c reuse cost, c008798 reply with pressure or lineage, c008798 linked lineage, c008798 bound with lineage or holdlineage, and c008798 final threads. The linked and bound patches include experimental tests. Later instrumentation adds presence fields and supports more batches without changing screen prompts. Never reuse an output path. Resume only after a complete event and guarded release.

## Integrated gates

From the checkout with preexisting local tests and CLI verifier, use a new absolute output path for each run.

```sh
T=/private/tmp/da-gates
bash docs/step7s7cb/regression.sh 36608bd "$T"
bash docs/step7s7cb/summarize.sh "$T"
bash docs/step7s7cb/native.sh "$T" vocabulary
```

regression.txt includes digests, skip list and pass counts. Tracked 407 and maintained 1,153 passed with eight vocabulary skips each and one digest deselection in maintained. The export script applies the prior maintained.patch only there. Raw checkout not claimed green. Both CLI verifiers passed (147 and 801 unittest cases), both Node 20/20. V1.jsonl has nine guarded passes including the deferred checks and both holders clear. All four experimental patches applied with patch -F0 -p1 against their recorded bases and matched logged SHA256 changes.
