# 7S8B evidence

The [handoff](../STEP7S8B_RESOURCE_ADMISSION_HANDOFF.md) interprets the measurements. The [restart log](../STEP7S8B_RESTART.md) records commands in order. Start with the committed evidence. None of the following inspection commands runs inference. Use the repository root and project virtual environment.

```sh
export PYTHONPATH=. py="$PWD/.venv/bin/python" D="$PWD/docs/step7s8b"
"$py" -B "$D/report.py"
"$py" -B -m pytest -q -p no:cacheprovider "$D"
```

## Offline replay

`replay.py` and `adverse.py` as scripts write the JSON artifacts beside them. Use a disposable export at the recorded app tree for regeneration. The tests compare directly in memory. Policy decisions come from NativeMemoryPolicy.check. Calculated fields only describe distances to its thresholds. policy-before.json is the serialized matched dataclass.

Each replay.jsonl line covers one A ledger under [step7s8a](../step7s8a/README.md). Decode each sample with `dict(zip(record['columns'], sample))`. Read the original by **one-based** line number. All memory distances are MiB except available (percentage points) and pressure (kernel code).

- G, Q and reserve are pool less each entry floor and the running reserve. Applied uses the actual check options including explicit minima and post-weight allowance. Negative means below. A missing decision or holder observation is null. Holder clearance is point evidence. The preflight check follows earlier holder probes. Holder events in measurements.jsonl are separate file-specific observations.
- Reference is the A ownership entry line, first memory observation outside an interval, or exact recorded baseline in B. Swap and pages are changes from this reference. A didn't save every paging baseline. Its interval reference spans multiple guard windows and can differ from a turn or outer guard baseline. Swap was flat and cumulative pageouts nondecreasing. No attempt to recover exact missing baselines.
- Cold begins at the successful entry immediately preceding construct and extends through the last loading check or constructor end. This includes outer worker checks while constructing. Resident ends just before release. Outside includes preflight, between-owner checks and shutdown. W worker_read can duplicate checks. Delayed result copies have no reliable sample time. Summaries count only actual in-interval guard calls. Named checkpoints, delayed values and worker_read remain individually available.
- replay uses recorded options and reference above. addQ is a fresh, hypothetical Qwen entry at a resident Gemma reading with itself as paging baseline, as for incremental admission. No second owner, holder test or future paging is simulated. Only denied events represent actual guard refusals.
- Phase minima and below counts apply to observed guards. spans_s sums time **between adjacent below-floor endpoints** within a phase. A lone point contributes zero. Neither occupancy nor true time below threshold can be inferred between samples. gap_s is the longest interval between guard calls within ownership. Recovery is seconds from released to the next timestamped host sample, its pool and source line. Later samples may contain new work. Times are seconds since observer start unless otherwise indicated.
- adverse-replay.jsonl preserves aggregate-only history apart from individual G6/H readings. Historical constants are transcribed from the cited summaries, with local source digests in verification.txt. They do not require access to private archives. For each named sample freshG, freshQ and same_* isolate current entry and resident checks with identical current and baseline counters. Peak pressure and whole-journey deltas stay separate. Neither G6 nor H supplies all guard reads. H event times identify the matching model in the top-level ledger.

## Weighted observer

Apply journey.patch **only in a fresh isolated linked export** of eef7fe6 prepared as in the restart log. From that directory use `patch -p1 < "$D/journey.patch"`. The diff narrows A to one application journey, records the exact guard baselines and extends only the test listener startup poll window. No product timeout changes. The observer expects an absent private sibling synthetic directory and opens B_LEDGER exclusively. Never point it at personal storage or rerun a completed attempt.

[The A definitions](../step7s8a/README.md) apply to p, peak, vm, m, reported allocations, native draws and clock origins. Guard calls include full policy options. A guard is emitted on acceptance. The second check_quiet per owner is the model_params boundary. Holder events wrap the actual probes. The series start and end clocks are began and t, with completion offset t minus origin for scheduled samples. target is requested offset. live and loading describe the start of the probe. A read can cross a transition. The synchronous before_close probe precedes the timed native close. Post-close and generation probes are asynchronous. They never gate handoff. Counters are sampled serially and have observer cost. Use first_draw for the draw timestamp and draw_sample for the nearby host observation. Do not infer instantaneous maxima or combine overlapping memory metrics.
