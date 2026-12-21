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
