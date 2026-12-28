# Local runtime evidence

## Measurement and boundaries

Real Apple M3 Pro, 18 GiB unified, llama-cpp-python 0.3.38. [Initial checks](recovered.txt) and model records come from the isolated native exports. Gemma 4 E4B IT QAT UD Q4_K_XL with 4,096 positions, Qwen 3.5 9B Q4_K_M with 2,048. Full offload requested and MTL0 checked after every monitored load. Last-row outputs, existing embedding configuration, normal lazy L2 and 60 s concurrent idle release. The local concurrent setting requests an experimental, conditional pair. It does not prequalify one. Isolated concurrent and protected overrides for comparison. The initial conservative 9 GiB Qwen entry threshold transitions to 8 GiB only through existing verification. No pressure, resident model, context, cancellation, CPU or memory-policy workaround.

The [observer](mixed.py) checks application counters during active generations and at foreground and idle boundaries. The separate guard during idle compares against the post-startup reading. The startup-to-release totals can differ. Record scheduler terminal status separately from consumption, delivery latency from recorded terminal to observation of committed answer. First text is the first nonempty public callback. Native sample timestamps use the generation checkpoint after each draw. Count only Qwen checkpoints strictly between Gemma's first and last draw on distinct threads and contexts. This establishes overlapping native sampling windows. Kernel scheduling is unmeasured. Report system VM independently of Mach RSS and physical footprint. Peaks are samples, not a sum of accelerator allocations or a measure of savings.

## Baseline sessions on 2511db3

* Protected [standalone ferry](qferry_3023.jsonl) took 52.615 s of Qwen execution. Its $141 + $23 + $12 = $176 total beats $184 by $8. The consumed answer and follow-up reopened in five entries, none pending.
* M1 never reached a load, due to a local observer name collision. [M2](M2.jsonl) reached both Metal contexts. A single worker draw preceded pressure 2 and cancellation. Qwen closed at 15.518 s, Gemma at 15.743 s. [M3](M3.jsonl) failed during construction at pressure 2 and a subsequent room job was refused under cooldown. Interrupting the idle observer ended the attempt. Both returned to pressure 1. Neither earns overlap or endurance credit.
* [P1](P1.jsonl) demonstrates actual protected sequencing. Gemma closed at 11.843 s before Qwen opened at 14.275. Qwen closed at 68.696, Gemma reopened at 70.309. Ferry execution took 54.276 s. A later worker cancelled after 30 draws. Python execution took 56.191 s. Both completed jobs delivered before the observer stopped at 463.09 s on cumulative pageouts of 9.91 MiB against 8 MiB. The two large wall jumps added 279.522 and 551.071 s to wall time alone.
* After the user closed Chrome, available VM measured about 13.93 decimal GB. [M4](M4.jsonl) admitted both models. Four foreground windows had 24, 43, 34 and 17 Qwen draws. Median first/complete/decode were 1.008 s, 2.994 s and 11.915 tokens/s during overlap, versus 0.857 s, 1.603 s and 34.092 tokens/s across 34 other non-work requests in this run. These have different content. The 62.152 s cold ferry execution included four foreground turns. The warm room worker ran for 64.052 s without loading again. Delivery took 3.762 and 2.688 s respectively. Qwen closed at 212.249 s, loaded again at 269.547 and cancelled after 31 draws. The next close was at 333.003. A later idle load started at 1595.800 without another user work request. The evidence does not conclusively identify that request. Pressure 2, swap up 79 MiB relative to a recent sample and 71 from entry, then release and abort at 1606.981 s. No substantial monitor wall discontinuity inside M4. A wall gap before resumption receives no credit.
* [Recovered P1 and M4](reopen.txt) had 28 and 88 entries. Every emitted assistant answer matched on reopen with zero outstanding deliveries. This was an offline check after close, not a continuation of either clock.

|Attempt|Entry / low / exit available VM, GiB|Sampled peak RSS / footprint, GiB|Peak pressure|Swap delta, MiB|Pageout delta from entry, MiB|
|---|---|---|---:|---:|---:|
|M2|12.090 / 3.435 / 10.113|6.919 / 0.623|2|0|1.422|
|M3|11.895 / 3.361 / 11.262|7.397 / 0.527|2|0|0.906|
|P1|12.138 / 6.235 / 12.971|5.277 / 0.518|1|−24|10.063|
|M4|13.173 / 2.746 / 10.416|8.049 / 1.018|2|+71|2.734|

M4 Kokoro after idle release emitted PCM at 2.076 and 3.503 s, leading first word events by 82.64 and 80.15 ms. All 4 and 37 word events reconstructed the public pieces and committed text. Voice mix af_bella 0.45, jf_tebukuro 0.40, af_nova 0.15 at speed 1.05. No physical playback measurement, simultaneous Qwen plus speech synthesis demonstration or cadence assessment. The checkout's saved TTS setting was off. The isolated speech runs enable the existing configuration. No persistent configuration change.

## Production terminal and recovery controls

On [controlled delivery](final-controlled.jsonl) a synthetic executor and paused dispatch allowed conversation about a cat before the answer. Gemma retained $48/$54/$53, winner Orchid and $5 advantage. Seven entries reopened. In the [outage](final-failure.jsonl) an authorized job failed before native work. The model reported no result and honored no retry. The next conversation picked the aquarium then switched to the planetarium when sold out. The failed-task session reopened four entries. Both had zero pending. These injected cases carry no Qwen reasoning or overlap credit.

[Final Kokoro](final-speech.jsonl) at 320 emitted 3 and 34 word deltas with audio/word times 2.648/2.729 and 3.196/3.280 s, complete streams 3.536/14.145 s. Public pieces, saved message and word concatenation agreed in both cases. Nonempty PCM came first. Same voice and speed as M4.

[Matched timing](timing.txt) uses all four E reference exports, their original cases, histories and actual seeds, compared with 43b7674. Every rendered Gemma frame and answer matched, one local generation per turn. First after load is kept separate. Time includes public streaming, excludes speech. Median seconds except P95 completion, nearest rank within group.

|Group|n|First E → F|Complete E → F|P95 E → F|Median decode tokens/s E → F|
|---|---:|---|---|---|---|
|First after load|4|0.801 → 1.013|1.566 → 1.824|1.701 → 1.954|34.21 → 30.67|
|Warm singles|16|0.848 → 0.997|1.708 → 1.917|1.998 → 2.217|34.16 → 31.75|
|Openings|4|0.823 → 1.020|1.321 → 1.640|1.581 → 1.830|34.75 → 30.60|
|Follow-ups|36|0.334 → 0.479|0.819 → 1.006|1.683 → 2.071|34.80 → 31.41|

Slower across the matched samples, still near the stated median targets. Historical measurements were taken at a different time and host load. No attribution of this difference to a particular code change. [Gate parity](gate.txt) separately covers 35 D-C controls, 16 owners and 21 recall turns. All matched their E inputs, routes and answers. Six gate delegations and one recall-panel delegation used verified dispatch with cancellation. The controlled panel has no native Qwen execution.

The actual sampler observer runs at construction, including after reload. The integration driver’s plan metadata defaults to 320. Use the case, worker or replay seed and actual sampler rows for overrides. Ordinary Gemma decision grammar uses temperature 0, speech generation 0.8, top-k 40, top-p 0.95, min-p 0.05, repetition penalty 1.1. Structured delivery paths can instead use 1.05. Qwen private and constrained final sampling use temperature 1, top-k 20, top-p 0.95 and min-p 0. Limits remain 1024 private positions and 72 seconds under the bounded worker policy. Inspect the logs per pass for the actual grammar and settings.

## Monitored release

The [paired attempt](Ffinal1.jsonl) saw normal pressure but crossed the pageout ceiling on the first worker construction. Terminal paging_guard cancellation at t=24.030, exit at t=24.604. [Reopen](recovery-final.txt) matched all ten entries and no pending delivery. Do not claim that sufficient preflight VM alone makes the pair safe.

The [protected run](Pfinal1.jsonl) completed **1,801.377 seconds** from the post-startup monotonic origin. Release and 13 reopen checks finished at t=1806.247 from observer start. No wall discontinuity above 0.5 s between wall samples. A lighter workload than M4 with spaced idle periods, 38 ordinary/request turns including one explicit worker job, one automatic delivery, two extra speech turns, 224 monitor samples and 600 successful memory checks. Fully protected, no overlapping generation claim. 65 sampler initializations used seed 3023. [Independent audit](finish.txt) compared all emitted assistant answers, reopened 81 entries, found no pending finding, confirmed a single authorized job in terminal diagnostics and matched four source IDs in a maintenance segment.

* Available system VM 13.052 → minimum 6.497 → 12.157 GiB. Pressure 1 throughout. Swap 1691.06 → 1675.06 MiB. Pageouts +7.188 MiB from startup. Peak sampled RSS 5.832 GiB and footprint 0.995 GiB. [Raw measurements](resources.txt). No hardware savings claim.
* Gemma closed at t=14.985, Qwen loaded at 18.899, executed 59.436 s and closed at 78.750. Task queue 2.829 s, no observed duplicate. Gemma reloaded at 80.646, delivery 2.931 s after terminal observation. One non-user Qwen generation later at t=1589.911 during maintenance. Gemma had closed at 1586.281 and returned at 1611.736 after Qwen closed at 1610.247. Five observed loads and five closes. The test does not continuously sample internal queue depth or stress multiple pending jobs.
* Median first/completion/decode across 37 non-work replies 0.974 s / 1.647 s / 31.039 tokens/s. Median prefix reuse four tokens across this mix of sessions. Early/late apron question first text 1.286/1.405 s, ownership 0.670/0.495 and 15% question 1.331/0.420. The responses and history differ. No consistent drift in this small probe. Kokoro's 4 and 24 events exactly reconstructed both answers. Audio led by 83.62 and 83.71 ms.
* Savings survived a technical detour. An editor correction survived until the end. She remembered the spoon and mole name after Python but credited the user for her own “Barnaby Burrow”. A later direct prompt kept Spike's role and the $141 base, $1 per person and $12 fee without stating the $176 total. Two thirds of 81 was 54 in a story detour. Different inputs and context preclude a matched improvement claim.

This completes the requested lower end of mixed-session elapsed testing. Extended high-duty, continuously concurrent and [multi-day testing](BENCH.md) remain open.
