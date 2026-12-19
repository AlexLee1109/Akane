# Reproduce the 7S8A measurements

Run locally on the same Mac with the project virtual environment. The configuration probe reports only model settings and override classes. The measured processes use the tracked application, local linked GGUFs, new temporary storage and the existing protected sequential choice. No installed services. Commands below use a fresh parent directory and exclusive ledger creation. Run each stage once, inspect its final records and check holders before continuing. Stop on unsafe conditions. Do not resume a failed workload by rerunning the command.

```sh
export R=$PWD py=$PWD/.venv/bin/python
export T=$(mktemp -d /private/tmp/akane8a.XXXXXXXX)
mkdir "$T/tracked"
git archive 4e7f8ef app tests scripts pyproject.toml docs | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
"$py" -B - < docs/step7s8a/config.py
cd "$T/tracked"
"$py" - idle < "$R/docs/step7s8a/run.py" 2>../idle.err
"$py" - worker < "$R/docs/step7s8a/run.py" 2>../worker.err
"$py" - application < "$R/docs/step7s8a/run.py" 2>../application.err
"$py" - remaining < "$R/docs/step7s8a/run.py" 2>../remaining.err
"$py" - receipt < "$R/docs/step7s8a/run.py" 2>../receipt.err
"$py" - < "$R/docs/step7s8a/inventory.py" > ../inventory.txt 2>../inventory.err
"$py" - < "$R/docs/step7s8a/counts.py" > ../counts.txt 2>../counts-probe.err
"$py" "$R/docs/step7s8a/report.py" "$T"
```

The application stage here used 8a5da4d. It asserted after the failed 202-box turn. The remaining stage ran 138 boxes before its copied fixture failed the storage permission check. The final observer keeps the failed turn, separates the receipt workload, sets a private process umask and verifies fixture access before native startup. It avoids repeating completed inference. For a future application run it also proceeds to reopening after the empty long failure. This additional path was not exercised in the recorded application ledger. Only receipt used the final script end to end. No failed resource admission was retried.

The vocabulary-only counts script reports box count, characters, bare input tokens, rendered positions with an empty session, reserve and fit error, followed by bare worker task positions. No BOS or special parsing for bare text. The first sizing check used the same bare L1 count between application and remaining. The separate initial inventory used the sysctl and display queries in inventory.py, memory_pressure -Q, vm_stat, sw_vers and `ps -axo rss= | sort -rn | head -10`. Only aggregate sizes were read.

The .err files are transient diagnostics. Only numeric counters, filtered initialization logs, synthetic identifiers, public answers and validated findings belong in the ledgers. No sampled token IDs or reasoning text. The observer evolved during this run. Idle preceded worker_read logging and both preceded backend_delta, first_peak and historical_evidence timing. The saved observer includes these fields on future runs. The report also accepts the original ledgers. For a read-only summary of the committed observations run `.venv/bin/python docs/step7s8a/report.py`.

## Ledger conventions

* t is monotonic seconds since observer startup after minimal imports. The python event includes a UTC wall-clock anchor at emission. Timed function events are returns or unwinds. ms is inclusive elapsed milliseconds and cpu is calling-thread CPU milliseconds, excluding other threads. Do not sum nested spans. Startup checks, two-second preflights, one-second idle probes, final two-second waits and synthetic seeding are outside request latency.
* p is [RSS MiB, physical footprint MiB, virtual MiB, native threads], from Darwin proc_taskinfo and rusage_info_v2. peak and n describe component maxima and count from an extra 100 ms observer thread within a span, excluding unsampled endpoints. report.py includes event p readings in ownership peaks, starting at the last check before construction and ending before release. fd counts /dev/fd entries less the enumeration descriptor. Includes the ledger. python_threads includes the sampler while running.
* Virtual size counts address ranges. RSS counts resident pages charged there, including file mappings. Footprint is the OS accounting charge, which can omit shared/file-backed resources. Neither isolates Metal. GGUF bytes describe the file. CPU_Mapped and MTL0_Mapped are backend spans, potentially overlapping each other or the same file regions. Metal allocation messages can include rounding and other buffers. Never sum these with each other, RSS, footprint or host deltas. No per-mapping residency, exact GPU high water, allocator attribution or private native handle census.
* m is [memory_pressure -Q percentage, kernel pressure code, used swap MiB, cumulative pageouts MiB, VM pool bytes]. memory is the named equivalent. Guard events observe existing policy.check calls including repeated samples. The VM pool sums free, active, inactive and speculative pages. Active pages need not be reclaimable. Percentage is a separate OS signal. Minimum pool and growth in report.py use the entry guard sample and subsequent successful checks while that model owns the slot. Review denied and interrupted rows separately. Other applications affect every system reading.
* vm comes from a nearby vm_stat query in pages of 16 KiB. Pageins and Pageouts are cumulative host counts. Compressor stored counts logical pages and occupied counts physical storage. Wired, free and file-backed are system categories. These counters describe different populations. The snapshots are sequential, never atomic. MiB = 2^20 bytes, GiB = 2^30 bytes, GB = 10^9 bytes.
* check_quiet covers entry and model_params. _model follows weights and _ctx follows context initialization. construction_end includes role adapter initialization and captures the binding's allocation reports via its logging callback. Guard monitors and resource calls remain live. No forced synchronization, cache flushing, vmmap polling or inference reconfiguration.
* input records exact rendered SHA-256 and positions including the template. stop pairs in order. evaluated counts the binding's first eval input after prefix handling. prefill is Python eval wall seconds, which can end before asynchronous work. backend_delta is the difference in llama_perf_context [prompt positions, prompt ms, decode evaluations, decode ms, graph reuses]. Counts can differ by one from Python on the first call or around the worker boundary. The exact backend classification was not isolated. Use the backend pair only for backend prompt rate. Graph reuse differs from token reuse.
* draw1/2 are seconds from stream observer entry. first_token_seconds and first_text_seconds are Akane's stream-relative checkpoints. On Qwen the latter marks structured output, never a public user token. final_start is the second generate call relative to entry. transition is last private draw to this call including pending evaluation submission and sampler release. first_final includes the next draw. Decode rate uses Akane's (sampled minus one)/(total minus first token), including sampling, streaming and transitions. Sampled positions include protocol and stop positions. HTTP ttft and seconds span client send through first delta and stream completion. Public tokens are retokenized without BOS. Continuations become visible after durable commit and are observed via app.messages.
* Cost includes wrappers, in-process timers, line flushes, guard reads and scheduler interactions. Sampling can miss fast peaks. G4 uses a vocabulary-only authorization fixture and cumulative guard baseline across two worker tasks. G6 B pauses dispatch until acknowledgment and authority checks finish, then releases it. Other turns pause background work and cancel any unexpected admission. The validated press control uses the existing G4 host and S7A synthetic receipt on the same protected foreground model. No disk-cold or sustained-use claim.

## Regression provenance

Executed before weighted runs. T was /private/tmp/akane8a.N5aBeWJo, H was /private/tmp/akane6h.qaNv2UoZ and S was /private/tmp/akane7b.zdGApwq4. Used sh "$H/over.sh" maintained, node --test tests/*.cjs from tracked, sh "$S/gates.sh" and "$py" "$S/checkrefs.py" from T with H and S exported. The local helpers are historical scratch. Equivalent operations follow for when those directories are gone.

1. From the checkout create a second export of app tests scripts pyproject.toml. Copy tests/*.py and tests/fixtures into tests, scripts/*.py and scripts/*.json into scripts, docs/step7b-planning/gguf.json, docs/step5b-baseline-character.md and docs/STEP7S5C_NATIVE_RESULTS.md under their relative paths. Link models as above. This overlay needs the local maintained files.
2. For Python gates export AKANE_NEXT_L2_CONCURRENT=false. In each export run "$py" -m pytest -q -rs tests. In tracked run "$py" -m pytest -q tests/test_step7s5g3.py and "$py" -m scripts.evaluate_step7s5b, then d and f. Parse lines as JSON, drop only top-level keys ending in _ms, hash json.dumps(rows,sort_keys=True).encode() with SHA-256. Compare with regression.txt, which reports ordered equality to H.
3. From tracked pipe docs/step7s6e/freeze.py to "$py" - and compare stdout to docs/step7s6e/bytes.txt. Repeat for F freeze.py with validate_model_files() replacing the historical headers argument, compare to F native.jsonl. For C freeze.py change imports only, using inference.resources for background.l2_memory, dialogue as character and routing as decisions, inference.model for conversation.model. Compare stdout hashes to regression.txt. The fixed G3 replay uses the following stdin with "$py" - in tracked.

```python
from itertools import count
import uuid, pytest, sys
from pathlib import Path
from tempfile import TemporaryDirectory
numbers = count(1)
uuid.uuid4 = lambda: uuid.uuid5(uuid.NAMESPACE_OID, 'qualification-' + str(next(numbers)))
sys.path.insert(0, 'tests')
from test_step7s5g3 import test_recovered_synthesis_includes_fitted_inputs
for older in (True, False):
    with TemporaryDirectory() as tmp:
        test_recovered_synthesis_includes_fitted_inputs(Path(tmp).resolve(), older)
```
