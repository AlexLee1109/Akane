# 7S9A/B closed

No pending run. Branch `7s9ab-speech` starts at 79462e329235896e54b06ac124db32278e5f307d. Retain the local 7S7Q and H-B overlay when integrating. The branch alone omits earlier unpublished edits. Both [7S8I manifests](STEP7S8I_RESTART.md) passed before measurement. The two measured runtime files still match. The live probe checked 753 system positions and 4096 Gemma context. Qwen remains at 2048. No changes to inference, prompts, routing, storage, admission or libraries.

## What shipped

Gemma public deltas reach `app.server.stream_events` via Application.run_turn. Voice-off forwards the original text directly. Voice-on sends only this public stream to [SpeechStream](../app/ai/speech/tts.py). One CPU worker per reply now starts the cached Kokoro engine while generation runs. It can finish initializing after cancellation. This trades earlier memory use for faster cold playback. There is no application startup preload.

Sentence boundaries retain punctuation. Common titles and a.m./p.m. stay attached. A long unfinished opening can release at a comma or semicolon after nine words with three more words in view. Complete sentences take priority. Short questions keep their context. This can still split a list or join adjacent sentences after a time abbreviation. There is no syntactic parser.

Existing markup cleanup, US English phonemizer, Japanese `akane` override, 45/40/15 Bella/Tebukuro/Nova mix and 1.05 speed remain. The detached possessive now produces `akanez`. Simple dollar amounts through six whole digits with optional two cents digits expand for speech only. The displayed amount gets a proportional word interval. [Phoneme comparisons](step7s9ab/phonemes.json) cover names, contractions, dates, times, version numbers and technical terms. Dates can still use cardinal numbers. Other names retain the English phonemizer's accent. No general currency, abbreviation or date rewriting.

The worker still emits clipped mono 24 kHz signed little-endian PCM as base64 before approximate word deltas. The presenter attaches trailing spaces to the last word and uses chunk duration without accumulating an extra beat. [Web Audio](../app/ui/static/voice.js) decodes directly into the channel and schedules ordered sources with a 20 ms lead, previously 50. [Popup](../app/ui/static/app.js) lets final mouth cleanup follow source completion while the input is available. Disconnect, cancellation, replacement, teardown and Escape during the tail stop sources. Stale callbacks cannot stop a replacement. Speech settings still apply to the next reply. An in-flight ONNX call can finish after stop. Its output is discarded. Automatic findings remain separate from the original reply's audio.

## Measured timings

[Reduced results](step7s9ab/results.json) and [progress](step7s9ab/PROGRESS.md). One matched observation per input. Milliseconds from browser submission except native first token measured inside generation. Ready and enqueue share the first queue put. Samples mark float output, PCM marks the encoded server event. Signal is the first above-threshold sample detected by a muted Chromium analyser polling every 4 ms. The HTTP harness uses the production stream generator and voice.js. It does not measure the native WebView, physical output latency or human perception.

| Input | Native first | Public | Ready | Synth start | Samples | PCM | Received | Signal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paint before |888|966|1072|1072|2145|2146|2148|2250|
| Paint after |913|1016|1117|1117|1618|1619|1620|1683|
| Sky before |128|215|932|932|2370|2373|2375|2497|
| Sky after |131|221|944|944|2396|2399|2401|2467|
| Technical replay before |—|46|950|950|2619|2622|2623|2734|
| Technical replay after |—|45|514|514|1278|1279|1280|1339|

Live text and PCM were identical across the two versions. Native first token was slightly slower in both pairs. The cold benefit came after generation began. Warm synthesis did not speed up on sky. Client receive-to-schedule fell from 25.6 to 0.8 ms there. The price case started later, 553 to 1651 ms, because the baseline spoke “Dr.” in isolation. Its 48 ms scheduling gap disappeared. No positive scheduling gaps in the candidate. The serious reply's last delta shifted from 507 ms after source end to 242 ms before. Final words appeared 167–413 ms before end across candidate replays. The first visible delta was within 12 ms of detected signal in these cases. Long words, stalls and suspended audio contexts can still drift. The avatar uses stylized text-driven mouth movement. Source lifecycle was tested with doubles, without visual evaluation.

| Paired listening samples | Original | Retained |
|---|---|---|
| Technical clause | [WAV](step7s9ab/before-technical.wav) | [WAV](step7s9ab/after-technical.wav) |
| Title, dollars and time | [WAV](step7s9ab/before-price.wav) | [WAV](step7s9ab/after-price.wav) |

WAVs concatenate PCM without transport gaps. No listening evaluation. The technical audio shortened from 7.64 to 7.04 seconds. Whether that improves phrasing is open. No claims about emotional delivery, emphasis or question intonation. The ONNX export lacks duration output, ruling out timed continuous mode. Existing trimmed audio had measurable silence at joins. Skipped added pauses, speed changes, voice changes and more aggressive splitting.

## Runtime and limits

Warm replay synthesis wall time divided by audio duration was 0.247 before and 0.236 after. Median calls rose from 451 to 544 ms with different chunk sizes. Process CPU during those calls averaged 505% and 499% on a one-core scale. Approximate pending queue depth peaked at two. [Optional build](step7s9ab/mixed.jsonl) engine initialization took 345 ms. Peak RSS rose from 2878 to 3299 MiB at initialization, reaching 3458 MiB after two turns. Peak RSS includes mapped memory.

**Live concurrent speech remains unqualified.** Preflight observed 2515 MiB free/file-backed against 5417 required. No paired load. A [protected attempt](step7s9ab/protected.jsonl) did not complete and lacked usable terminal telemetry. The [diagnostic repeat](step7s9ab/handoff.jsonl) emitted acknowledgment PCM at 3.92 s. The [guard](step7s9ab/guard.log) stopped Qwen at pressure 2. The scheduler reported CANCELLED and the worker unloaded. No verified private-token overlap, interference estimate or successful live finding in this phase. No further load attempts. Keep concurrency off.

[Maintained export](step7s9ab/pytest.log) passed 810 tests and 181 subtests once with the optional build. [Focused](step7s9ab/focused.log) passed 11 including cancellation during synthesis, settings, exact text and publication while synthesis was blocked. [Node](step7s9ab/node.log) and [activity](step7s9ab/activity.log) passed 27 including ordered PCM, stale callbacks, cancellation, disconnect and teardown. Session and restart coverage includes maintained controlled tests. No physical device or full popup restart trial.

## Restart and rollback

From the measured working tree, close previous owners and run `.venv/bin/python -m app popup`. The saved voice preference remains off. Enable voice in settings for subsequent replies. The installed library remains default. Follow [7S8I](STEP7S8I_RESTART.md) for explicit selection or recovery. To undo only this phase after shutdown, revert its commit on a clean branch or restore just the three production files from the base after checking for later edits. Preserve earlier overlay changes.

Offline reduction uses `.venv/bin/python docs/step7s9ab/reduce.py`. The maintained suite used `LLAMA_CPP_LIB_PATH="$PWD/native/7s8i/lib" bash docs/step7s8i/regress.sh`. New tests use `.venv/bin/python -m pytest -q tests/test_step7s9ab.py` and `node --test tests/*.cjs` for all client tests. For a new isolated replay set PYTHONPATH to the root and NODE_PATH to the local playwright-core 1.62.1 parent with Chromium installed. Run `.venv/bin/python docs/step7s9ab/replay.py NEW` using a fresh label. Labels beginning with live load Gemma. Use the corresponding application revision for each comparison. The [mixed observer](step7s9ab/mixed.py) accepts a fresh output path and optional --protected. Do not repeat under current headroom.
