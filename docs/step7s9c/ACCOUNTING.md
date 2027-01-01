# Integrated runtime measurements

[Results](results.json) come from [report.py](report.py) and [reduce.py](reduce.py). All timings below are observations on one 18 GiB Apple M3 Pro. Model startup, each user request, native inference, task queueing and client scheduling have different clocks. The in-process observer checks prefix identity, deltas, PCM format, model lifecycle and cancellation. It adds work, and the two-second host samples can miss short peaks.

## Protected interval

[Endurance](Endurance.jsonl) began at t=2.613 and finished at 1802.677, **1,800.064 seconds** uninterrupted, with no guard event. First Gemma load took 1.506 s before the workload. The first close of the application and holder check completed at t=1802.922. The second preflight at t=1803.107 belongs to the unsuccessful restart attempt. All interval aggregates exclude it. No duration from any other file was added.

Times below are median milliseconds except throughput, KV positions and counts. Native first measures the first draw from generation start, including private routing. Public, reply, segment, PCM, first text and done start at submission. Reply is return from run_turn. First text is the first streamed word event. Done includes paced speech presentation. Draws/s is the native decode metric for the initial call. Acknowledgments can involve an additional generation. Cold means the first request after model open. Switch includes a change of session following automatic delivery.

| Group | n | Native first | Public | Reply | Segment | PCM | First text | Done | KV reused | Draws/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary cold | 2 | 932 | 1,052 | 2,502 | 1,484 | 2,666 | 2,730 | 14,739 | 0 | 32.77 |
| Ordinary same session | 27 | 150 | 252 | 1,093 | 726 | 1,955 | 2,017 | 9,240 | 943 | 34.41 |
| Ordinary switch | 9 | 154 | 256 | 1,242 | 645 | 1,653 | 1,717 | 7,087 | 753 | 34.17 |
| Acknowledgments | 2 | 211 | 2,508 | 2,508 | 2,508 | 3,517 | 3,581 | 12,326 | 753 | 20.34 |

All 38 non-task turns had one generation. This includes an explicit comparison answered directly. The same 753-token prefix was asserted across 43 Gemma generations, including delivery. The cold first turn reached public output at 1,096 ms and PCM at 2,381 ms. All 40 spoken turns delivered PCM before the first word and reconstructed the complete public reply. The 77 synthesis calls produced 338.71 s of audio. Aggregate synthesis wall time divided by audio duration was 0.278. Peak observed queue depth including the pending put was two. The server trace has no playback device.

## Worker timings

Seconds. Queue, load, private reasoning, finding and total are terminal diagnostics. Total ends at the task terminal, before automatic delivery. Publication measures observed time from native generator exit to the consumed result, including return to Gemma and polling. The task can start before acknowledgment playback finishes.

| Trace and task | Queue | Load | Private | Finding | Total | Exit to publication |
|---|---:|---:|---:|---:|---:|---:|
| Endurance workshop | 2.33 | 2.82 | 48.57 | 0.47 | 55.61 | rejected |
| Endurance passes | 2.13 | 1.47 | 33.18 | 2.72 | 40.92 | 3.19 |
| [Protected](Protected.jsonl) switch | 2.30 | 2.87 | 40.41 | 2.62 | 50.83 | 4.05 |
| [RecoveryLive](RecoveryLive.jsonl) earlier price | 1.69 | 1.45 | 45.30 | 4.32 | 54.58 | 3.81 |
| [Optional](Optional.jsonl) passes | 2.14 | 2.38 | 39.66 | 2.50 | 48.27 | 3.07 |

In Endurance the successful request reached worker acquisition in 2.38 s and publication in 43.39 s from send. It generated 679 private tokens and 34 finding tokens at 20.71 draws/s overall. The workshop produced 1,023 and five respectively. Its structured answer failed validation. Gemma reopened in 0.721 and 0.674 s. The protected handoffs released Qwen immediately, with native close times of 57 and 71 ms. The worker remained unloaded at the later idle check. The 60 s warm idle timer is covered by controlled cases.

In RecoveryLive the explicit stop reached native Qwen close in 115 ms and terminal cancellation in 1.033 s including foreground restoration. The cancelled session still contained only its question and acknowledgment 74.56 s after cancellation. The earlier foreground preemption took 2.09 s from the pending switch to terminal. The pressure interruption in Protected took 7.14 s from guard detection to terminal. These paths have different causes and cleanup costs.

## Desktop and timing limits

Real macOS WebKit, scripted form submissions and source/analyser hooks. Times in ms from each submit. The restarted acknowledgment used the pre-Escape client. Other entries are from the [corrected client](Escape-first.json). The analyser polls every 4 ms for amplitude above 0.01. Signal at the source cannot establish physical output latency.

| Turn | PCM received | Scheduled | First word | Signal | Received / started |
|---|---:|---:|---:|---:|---:|
| Cold painting | 2,048 | 2,049 | 2,109 | 2,114 | 4 / 4 |
| Technical, Escape | 2,043 | 2,044 | 2,101 | 2,119 | 2 / 1 |
| Voice off | — | — | 240 | — | 0 / 0 |
| Sky, replaced | 2,767 | 2,768 | 2,824 | 2,845 | 1 / 1 |
| Water | 2,132 | 2,132 | 2,191 | 2,211 | 1 / 1 |
| [Restarted acknowledgment](Desktop-restart.json) | 5,993 | 5,996 | 6,051 | 6,073 | 2 / 2 |

The first cold join had a **203 ms scheduling gap**. The next two joins and the acknowledgment join had none. These use consecutive AudioContext start times less preceding buffer duration. PCM arrived ahead of words. Words preceded detected signal by 5–22 ms on these spoken turns. Word intervals are approximate. The final full text matched concatenated deltas, including the muted tail. Avatar callbacks are text-driven even with voice disabled. The Escape stop was 172 ms after detected signal. No late mouth push or second audio source followed it.

## Memory and ownership

MiB, simultaneous values in each row except where marked. RSS includes file mappings. Footprint is the task ledger charge and can exceed RSS during compression. Compressed is the task counter. Host VM pool and free/file-backed pages are overlapping views. Neither anonymous pages nor compressor occupancy count toward the cold paired weight gate.

| Observation | RSS | Footprint | Compressed |
|---|---:|---:|---:|
| Empty app | 73.23 | 52.53 | 0 |
| Gemma ready | 2,856.97 | 343.02 | 0 |
| First Kokoro turn done | 3,451.09 | 901.85 | 0 |
| First Gemma close | 764.23 | 683.39 | 0 |
| Qwen with speech engine, largest ready sample | 5,900.39 | 1,017.51 | 207.31 |
| First Qwen close | 442.16 | 806.36 | 366.88 |
| Restored after successful delivery | 3,383.48 | 988.97 | 173.42 |
| Idle check at t=422.71 | 3,357.94 | 875.46 | 175.00 |
| Application closed, process still alive | 1,004.53 | 896.14 | 86.14 |
| Endurance independent maxima | 5,934.75 | 1,136.30 | 400.30 |
| Separate live user cancellation after restoration | 3,160.58 | 928.27 | 276.48 |
| Concurrent ready sample, separate run | 7,652.02 | 1,210.98 | 154.53 |

Closing the model owners leaves Python and cached speech state in process until exit. The first spoken row includes generation and other runtime costs. These deltas do not isolate Kokoro allocations. Endurance had three Gemma opens and closes, two Qwen opens and closes, and no overlapping model leases. All completed teardowns checked both holders.

| Trace | Pressure | Minimum VM pool | Minimum free/file | Peak anonymous | Peak compressor occupied | Swap increase | Pageouts added |
|---|---|---:|---:|---:|---:|---:|---:|
| Endurance | 1 | 7,072 | 2,250 | 7,871 | 2,939 | 0 | 1.06 |
| Protected, interrupted | 1–2 | 4,262 | 1,976 | 7,288 | 4,827 | 0 | 10.00 |
| RecoveryLive | 1 | 7,111 | 3,991 | 3,752 | 2,878 | 0 | 3.13 |
| Optional | 1 | 6,945 | 3,996 | 4,658 | 2,883 | 0 | 1.09 |
| Concurrent, interrupted | 1–2 | 3,466 | 1,396 | 3,903 | 3,563 | 0 | 2.81 |

Endurance swap held at 1,319.69 MiB. Host samples include unrelated processes. The cold worker needs an 8,192 MiB VM pool (6,656 plus 1,536 reserve). Gemma cold entry needs 6,144 MiB. The paired worker also requires 5,417 MiB in free/file pages. Running minima are measured after admission. The 512 MiB cold load allowance is already budgeted. Production keeps the 10% floor, entry pressure 1, background swap/pageout growth limits of 0/8 MiB against its baseline and resident foreground exceptions. The continuation observer additionally declined cold Qwen below 6,200 MiB. Protected admissions after Gemma release measured 7,931 and 9,154 MiB in Endurance.

[Concurrent](Concurrent.jsonl) reached 9,761 MiB VM and 6,237 MiB free/file at entry with Gemma and speech loaded. Qwen advanced from 110 to 217 draws during the other session's request. From the later first native draw to the earlier last checkpoint, the two decode intervals overlapped by 1.411 s. This measures native progress, without claiming simultaneous GPU kernel dispatch. Public/PCM/done took 321/1,369/5,770 ms. macOS afplay returned 0 for one 1.045 s PCM chunk during private generation. The mixed process peaked at 7,869.88 MiB RSS and 1,253.66 MiB footprint independently. Pressure reached 2 at t=35.967, free/file 1,435 MiB. The worker stopped after 252 reasoning tokens and zero finding tokens. Qwen closed at t=36.143, both holders clear at 36.768. No finding, explicit cancellation or idle reuse was reached in C.

The requested [recheck](Recheck.jsonl) compared four samples over 45 s with the prior pre-load reading. Pressure 1 and stable paging returned, but 9,381–9,481 MiB free/file was below the previous 9,754 MiB. For this retry alone the observer looked for a sustained 1 GiB improvement with no pool loss or paging growth. Even the prior baseline was missed. No model was opened. This additional precaution changes no application threshold.

## Earlier evidence

- The local 7S8H-B Q3 text workload had 6,263 MiB free/file at admission, independent peaks of 7,903 MiB RSS and 674 MiB footprint, pressure 1, a 5.83 s load and 43.27 s completion. Its success did not predict the speech-enabled overlap outcome here.
- [7S8I](../step7s8i/ACCOUNTING.md) measured 1,003 ms first, 204 ms switch, 207 ms warm public output and 36.96 warm draws/s on the installed library with a shorter matched replay. Its native reservations include Gemma/Qwen attention of 119/34 MiB, Qwen recurrent state of 50.25 MiB, Metal compute of 102.09/57.42 MiB and last-row buffers of 1/0.95 MiB. Optional lazy access covers a 545.625 MiB Qwen input table. Reservations, cached pages and task footprint cannot be added as separate costs.
- [7S9A/B](../STEP7S9AB_RESTART.md) measured 913 ms native, 1,016 public, 1,117 ready, 1,619 PCM and 1,683 signal for paint in muted Chromium. Its candidate replay showed no positive joins. Its paired attempt had only 2,515 MiB free/file and a separate protected attempt hit pressure 2. Today’s WebKit and native samples use different inputs, instrumentation and cache states. No percentage improvement or RAM saving is inferred.
