# 7S5G.1 · Engineering closure

**PASS WITH LIMITATIONS · December 13, 2026. Ready for 7S5G.2.** The controlled host and storage paths now reject the stale claims found in this audit. The full popup regression runs from tracked source. The prior retrieval results survived unchanged. This verdict covers engineering closure only.

| Gate | Decision | Basis |
| --- | --- | --- |
| A · Engineering | PASS | Corrected pending source checks, durable delivery validation, malformed archive recovery and automatic continuation fitting. |
| B · Security and authorization | PASS on exercised boundaries | Wrong profile, stale session, changed input, missing or withdrawn authority, cycles, invalid source order and duplicate consumption denied in disposable stores. No observed unauthorized execution or publication on retained paths. |
| C · Integration and regression | PASS WITH LIMITATIONS | Maintained suites passed, including controlled companion runs. Clean Python coverage is narrower. Actual template and token checks succeeded. Weighted lifecycle evidence remains historical. |
| D · Model intelligence | ISSUES carried forward | Routing, selection, judgment and behavioral integrity remain open. E's correct worker rejection became an incorrect public approval of Ash at $74. F's single successful conflict answer does not close it. No new intelligence score. |

[Issue register](STEP7S5_ISSUES.md) · [Progress](STEP7S5G1_PROGRESS.md) · [Prior checkpoint](STEP7S5F_CROSS_SESSION_HANDOFF.md)

## Starting state and evidence

Main at `92181b79c4f490d2333a5abea650044c71e21848`, eight ahead of origin/main. No staged changes. Recent checkpoints include B f4e6f77c, B.1 8acb2523, harness 3acc4fb8, A.1 3adb2cec, C 3fd75506, D d62586ca, E fcb728f0 and F 92181b79. The 4F qualification is the opening section of `469b478d:docs/STEP7S4CD_HANDOFF.md`. The only original A handoff found was `/private/tmp/akane-7s5a/handoff-draft.md` with unresolved placeholders. Use A.1 for complete routing measurements.

The nine pre-existing edits (+434/−131) stayed outside the checkpoint. These were `app/ai/conversation/native.py`, `app/companion/{next_adapter,server}.py`, `app/ui/{assets,popup}.py` and `app/ui/static/{app.js,index.html,runtime-settings.js,styles.css}`. The initial unstaged diff and the final unrelated diff both hashed to `4907fd4ffbc23dd28b67e5873d20ac0bbfe3c512` with shasum. Of 6,333 initial untracked paths, only the two standalone maintained Node suites enter the checkpoint. Both passed against committed UI without edits. No local reset module, configuration, private data, generated logs, model or unrelated test tree included.

The register's source key and crosswalk cover every original row, including superseded failures and partial improvements. The 35 IDs comprise nine resolved, seven mitigated, nine open, seven deferred, two model limited and one hardware limited. Critical S01–S03 are closed on the tested paths. There is no known unresolved critical finding in this audit. P03 tracks operational delivery separately from the incorrect public answer in J04.

## Regression and coverage inventory

| Run | Original | Retained |
| --- | --- | --- |
| Workspace Python | 968 passed, 464 subtests | 981 passed, 464 subtests |
| Clean source Python without GGUFs | 229 passed, 215 subtests, one skip | 240 passed, 215 subtests, three skips |
| Clean retained source with local GGUFs linked | Not measured on base alone | 243 passed, 215 subtests |
| Maintained Node | 15 local, no tracked CJS suites | 16 in workspace and 16 in export |
| Historical Node comparison | 17 passed, one failure | 18 passed with repaired fixture substituted |
| Focused Python on retained paths | Six failures and one pass on first new denial and pressure probes before fixes | 234 passed, 50 subtests in final ten-module run |

No maintained failures or collection errors. No other skips. Pytest counts include parameterized cases. Subtests are separate. The original 739-pass difference is **738 workspace-only test IDs plus one Qwen skip**. The retained 741-pass difference is the same 738 IDs plus that Qwen mask and two Gemma template cases. All 249 extra subtests are in the wider run.

**Collection comparison.** Exact node IDs, using `tests/test_<name>.py` below. The committed helper `tests/companion_http.py` supplies loopback support. Local `pytest.ini` lists tests and app/tests. The latter was removed in 637f4c2b. Explicit `tests` collection avoids discovery differences. Local suites are untracked, not filtered by Git ignore rules. Models, runtime files, caches and bytecode are ignored. The static assets needed by Node are tracked despite the static ignore pattern.

| Original modules | IDs | Inventory |
| --- | ---: | --- |
| 11 tracked | 230 | async_delegation, automatic_finding_delivery, independent_runtime, late_delivery, lazy_duplex, native, routing_marker_leakage, step7s5b, step7s5c, step7s5d, step7s5f |
| 30 local modules collect with committed helpers | 537 | advanced_memory, autodelegation, automatic_context, background, budget_and_recent, cancellation, character, compaction, config, context_integration, continuity, contracts, conversation_evaluation, decision_calibration, decisions, events, gemma_native, incremental_compaction, intent_only, interaction, json_storage, long_session, memory, mode_first, periodic_context, result_handoff, scheduler, session_resume, startup, terminal |
| 22 local modules fail collection without extra scripts | 201 | background_run, conversation_style_evaluation, inference_benchmark, instruction_consolidation, instruction_ownership, l2_reserve_evaluation, llama_memory_benchmark, model_configuration_evaluation, native_background, native_calibration, native_recovery, prompt_diagnostics, remote_l2, sampling_history_evaluation, static_prefix_audit, step7b6_admission, step7b6_recovery, step7b6_retest, step7b6c_memory, step7b6p1_admission, step7b7_evaluation, step7b8_evaluation |

Adding just the local Python tests to clean app code gave 22 missing-script collection errors. Adding the local Python scripts and fixture directory reproduced all 968 IDs. Without the two documentation fixtures and models, this intermediate tree had 939 passes, 442 subtests, 13 failures, 15 setup errors and one skip. Missing inputs were `docs/step5b-baseline-character.md` (two), `docs/step7b-planning/gguf.json` (25) and the Qwen file hashed by the llama memory benchmark resume guard (one). Incremental compaction also reads `tests/fixtures/step4c2_native_missing_aliases.json`. Restoring just the missing inputs in the temporary tree yielded 968 passes and 464 subtests against committed production. No suite required the nine local edits. Test collection and host access are separate concerns. Async, late delivery, lazy duplex and remote tests use loopback. Native readiness and admission need accessible host counters and holder checks.

**Historical tests.** The older queue fixtures hit repeat suppression or the short-input floor. A.1 established distinct tasks, kept refusal, expiry and restart assertions, and reported that warm-start divergence did not recur. Earlier wording and mock-capacity failures belonged to the recovered setup. No historical Python suite was reinstalled or requalified. Preserve the wider workspace tests for 7S6H.

**POPUP_ROLE.** At `469b478d:app/tests/test_automatic_delivery.cjs` the VM sliced only `renderBackgroundTasks` through the start of `fetchState`. Line 36 called the renderer without the role derived at the top of app.js. The committed renderer branches on the role. The default full popup hides an idle indicator. The companion can display Ready, Connecting, Offline or foreground state. The recovered full-popup test is valid. The repaired fixture evaluates the actual URL initialization with an empty search string, corrects its relative asset path and retains all indicator, unsent draft, stale update and delivery assertions. No production global or replacement UI. The two other historical tests remain comparison-only. No live window or browser retest.

## What changed and why

| Production file under app/ai | Added | Removed | Responsibility |
| --- | ---: | ---: | --- |
| continuity/task_findings.py | 46 | 15 | Share approval resolution with consumed history, validate pending fitted evidence and re-read the claimed archive. Withhold recursively malformed receipts. |
| continuity/json_store.py | 14 | 8 | Check durable evidence inside the locked pair read and both delivery writes. Keep idempotent retry confirmation. |
| host.py | 5 | 5 | Reject a foreign session handle before pin or recovery bookkeeping and pass the claim to storage. |
| detached.py | 6 | 7 | Route delivery through the validated committed pair. Keep worker origin and support checks. |
| conversation/interaction.py | 18 | 5 | Allow optional pre-task dialogue to yield when the complete continuation exceeds context. |
| **Total** | **89** | **40** | **Net +49** |

Replaced the URI-only pending check and separate continuation duplicate check with shared validation against an undelivered receipt. The scheduler still owns leases, runtime epoch and pins. The store owns current source validity and the atomic transcript boundary. Checks require additional locked reads for delivery. Large-profile tail cost remains unmeasured. No schema change, migration, dependency, model call, new service or prompt instruction.

Tests added 491 lines, including 276 unchanged local Node lines, 54 lines for the recovered compact indicator and 161 in test_automatic_finding_delivery.py, test_late_delivery.py and test_step7s5f.py. No evaluation code or historical artifacts changed. Rejected a dummy role, wholesale test restoration, automatically reapproving transcript content, loosening incarnation checks, increasing contexts, discarding corrections and rerunning semantic experiments.

## Authority, compatibility and restart

1. A semantic route can request analysis. The host checks the supplied-information scope and u0, exact active text, turn, profile, session creation and revision, cancellation and resource limits. Only a valid reservation permits acknowledgment. Status and historical evidence cannot supply an executable task. Remote work gets no new historical authority.
2. A committed source pair and exact earlier attachment anchor the worker. After borrowing, the worker checks current evidence, fits the prompt and binds the ordered source subset. Reordered, duplicated and altered references were rejected. IDs and URIs remain host-side. Historical URIs bind profile and conversation plus a digest of incarnation and payload. A separate receipt digest covers scope, receipt fields other than completion time and checksum, and local input text.
3. A normal, validated finding archives before publication. The historical reader checks delivered roots, live approvals, pending and blocked sources and ancestry. A missing root or cycle cannot bootstrap descendants. Cross-session exchange modification, deletion, replacement, corrupted findings, unavailable originals, same-ID foreign profiles, failed pairs, credential-shaped content and withdrawn ancestors were exercised. Historical reads left the source files unchanged.
4. A pending result with fitted approvals previously bypassed approval checks after borrow. Pending recovery now requires the recorded memory IDs and matching active attributions. A claim additionally requires an intact, matching, unconsumed archive. A withdrawal interposed between host validation and the locked write prevented both explicit and automatic delivery. The profile mismatch reproduced through an internal handle with matching ID and timestamp. No external exploit was established.
5. Automatic replies commit one assistant continuation and its task marker together, preserving the exchange revision. Explicit selection records the URI on the paired reply. Both precede scheduler consumption. Ambiguous publication, failed pre-commit synthesis, cancellation, replacement, reopening, retry and historical recall tests preserved the original transcript and exactly-once outcome on the exercised routes.

**Compatibility.** Flat popup and nested profiles retain their filename and lock rules. Older rows without completion metadata cannot be automatically reoffered. Pre-ID supplemental receipts with deletion ambiguity are withheld. A pre-digest unscoped record may still pass provenance checks, but its original output cannot be independently established. Scoped history requires a checksum. Current invalidation persists. A transient legacy withdrawal cannot be reconstructed. A new manual deletion drops approval content and stores an excluded_turn digest to suppress that exchange in sibling search. Old redactions lack the link. Separately retained transcript content can still exist and does not confer approval. These checks detect inconsistencies in a private local store, without protecting against someone rewriting every file. Keep a compatible reader and preserve the store on rollback. Older strict readers may reject newer optional fields. No real conversations or approvals were edited.

## Configuration, bounds and fitting

Python 3.13.3, pytest 9.1.1, Node 20.12.1, Jinja2 3.1.6, NumPy 2.5.1, PyObjC 12.2.1, llama-cpp-python **0.3.38** installed and pinned in pyproject.toml. GPU offload available on the 18 GiB Apple M3 Pro. Both model files were free and passed header checks. No relevant environment override or saved runtime-settings file. Only shared MODEL_PATH appeared in runtime overrides. Prefixed variables precede bare names, then local overrides, saved settings and defaults. Independent role defaults resolved under models. Automatic and asynchronous delegation, lazy local ownership and the concurrency request were on. Explicit disable and process-only sequential settings passed. Do not interpret the concurrency request as qualified simultaneous admission.

A host sample showed 13,053,509,632 available VM bytes, pressure 1. Current calibrated policy uses 5.5/7.5 GiB allocations and a shared 1.5 GiB running reserve. This snapshot grants no future admission. The 4F and separate responsiveness reports use different measurement points. Keep current guards and protected sequential operation. Startup, lease release, sampler cleanup, private reasoning isolation, cancellation in reasoning and final output, draining, restoration and shutdown were exercised with deterministic backends. C's grammar test used the real Qwen mask. No fresh weighted inference or paired model loading.

- Gemma 4 E4B QAT UD-Q4_K_XL, 4,096, thinking off. Measured 499 identity and conversation tokens without BOS. Ordinary reserve 256, spoken acknowledgment 612 + 64 on the probe, automatic continuation 384. D's 4,725 → 1,570 replay is historical. Fresh tests used the embedded Gemma template and controlled output. Six older 600-word pairs forced trimming with and without a later correction. The attachment ceiling still applies. Preserve the carrier, explicit support, worker-used turns and all retained post-task turns. If the task predates the window, do not assume any visible exchange is disposable.
- Qwen3.5-9B Q4_K_M, 2,048, thinking on. The native formatter counts the template and thinking prefix. Required input may reduce 1,024 private positions. Optional evidence cannot lower that fitted reserve. Keep 256 final, 72 seconds private and 120 seconds execution. A direct fitter probe gave 394/1,024/256 and 1,594/198/256. Larger required input was rejected before sampling. These stress inputs bypass host task admission only in the measurement.
- At most 32 directory entries examined including irrelevant entries, sibling transcripts at most 2 MiB, last 64 pairs per transcript, latest 64 eligible exchanges and 64 delivered origins retained globally. The active file can consume a slot. Filesystem order affects membership before ranking. Approval validation and JSON parsing can still touch whole documents. The limits constrain candidates without bounding all I/O or lock duration. L1 takes at most two earlier exchanges plus an attributed continuation when available. Each role takes at most one analysis. L2 shares 1,000 optional characters across at most four dialogue records, two approvals and that analysis. Unsupported ancestry yields a conservative miss. Keep the limits for G.3 and measure cost in 7S8.

## Fitted evidence

All **134 rows** matched before changes, after changes, on the model-linked clean export and in F's retained files after excluding only fields ending in `_ms`. The checks cover designated strings and attribution, not a blanket semantic accuracy claim.

| Evaluation | Per consumer, before and after | L1 / L2 peak input |
| --- | --- | --- |
| B, 46 rows | 13/13 development and 10/10 held | 3,415 / 734 |
| D, 38 rows | 11/11 development, 4/5 held, all 15 fitted hits attributed. Crates missed selection. | 3,068 / 319 |
| F, 50 rows | 23/23 development, 6/6 held, 1/1 local control | 3,530 / 504 |

Zero flagged unwanted or duplicate targets. Unrelated F bicycle and rainbow remained 792/200 and 790/198 respectively. Frozen [B](step7s5f/context.jsonl), [D](step7s5f/history.jsonl) and [F](step7s5f/retained.jsonl) rows are the durable comparison data.

## Reproduction

Run on the qualified Mac with loopback, host counters, macOS English sentence vectors and lsof available. Use a fresh directory and keep both local model files free. Run each vocabulary process to completion. The baseline used the original workspace before edits. For committed-source comparison use the indicated Git revision. Local-only Python suites and their fixtures are required for the workspace totals.

```sh
py="$PWD/.venv/bin/python"
d=$(mktemp -d)
mkdir "$d/base" "$d/final" "$d/overlay"
git archive 92181b79 app scripts tests pyproject.toml | tar -x -C "$d/base"
git archive 92181b79 app scripts tests pyproject.toml | tar -x -C "$d/overlay"
git ls-files -z app scripts tests pyproject.toml | git checkout-index -z --stdin --prefix="$d/final/"
git ls-files --stage app scripts tests pyproject.toml | shasum
"$py" -V
node -v
lsof models/*.gguf
vm_stat | head -2
"$py" -c 'from app.core.config import SETTINGS as s, runtime_preference_view; import llama_cpp; s.validate_model_files(headers=True); print(s.runtime_configuration(), s.l2_execution_seconds, runtime_preference_view({})[1], llama_cpp.llama_supports_gpu_offload())'
"$py" -m pytest --collect-only -q tests > "$d/work.ids"
"$py" -m pytest -q --tb=short tests/test_{step7s5b,step7s5c,step7s5d,step7s5f,late_delivery,automatic_finding_delivery,async_delegation,native,lazy_duplex,independent_runtime}.py
"$py" -m pytest -q -rs tests
node --test tests/*.cjs
(cd "$d/base" && "$py" -m pytest --collect-only -q tests > ../base.ids && "$py" -m pytest -q -rs tests)
(cd "$d/final" && node --test tests/*.cjs && "$py" -m pytest -q -rs tests)
ln -s "$PWD/models" "$d/final/models"
(cd "$d/final" && "$py" -m pytest -q -rs tests)
```

For the original coverage experiment, use the **base** versions of the tracked tests. The following replay after G.1 copies only the additional local files into the original export. The first collection and intermediate test run intentionally expose missing prerequisites. Keep the old Node fixture under app/tests only in the comparison directory.

```sh
git ls-files --others --exclude-standard 'tests/*.py' | while read -r f; do cp "$f" "$d/overlay/tests/"; done
(cd "$d/overlay" && "$py" -m pytest -q --collect-only tests > ../overlay.log)
cp scripts/*.py "$d/overlay/scripts/"
cp -R tests/fixtures "$d/overlay/tests/"
(cd "$d/overlay" && "$py" -m pytest -q --collect-only tests > ../plus.ids && "$py" -m pytest -q -rs tests)
mkdir -p "$d/overlay/docs/step7b-planning"
cp docs/step5b-baseline-character.md "$d/overlay/docs/"
cp docs/step7b-planning/gguf.json "$d/overlay/docs/step7b-planning/"
ln -s "$PWD/models" "$d/overlay/models"
(cd "$d/overlay" && "$py" -m pytest -q -rs tests)
git archive 469b478d app/tests/test_{automatic_delivery,background_task_polling,live_l2_progress}.cjs | tar -x -C "$d/base"
cp tests/test_{background_tasks,inference_details}.cjs "$d/base/tests/"
(cd "$d/base" && node --test tests/*.cjs app/tests/*.cjs)
cp tests/test_automatic_delivery.cjs "$d/base/tests/"
(cd "$d/base" && node --test tests/*.cjs app/tests/test_{background_task_polling,live_l2_progress}.cjs)
```

The retrieval loop ran with labels before, after and export. For a fresh committed replay run after at the workspace root, then export inside the model-linked tree. Compare synthetic fields to the original F rows.

```sh
label=after
for phase in b d f; do AKANE_NEXT_L2_CONCURRENT=false "$py" -m scripts.evaluate_step7s5$phase > $d/$label$phase.jsonl || break; wc -l $d/$label$phase.jsonl; done
(cd "$d/final" && label=export && for phase in b d f; do
  AKANE_NEXT_L2_CONCURRENT=false "$py" -m scripts.evaluate_step7s5$phase > "$d/$label$phase.jsonl" || exit 1
done)
"$py" - "$d" <<'PY'
import json, pathlib, sys
def results(path):
    return [{k:v for k,v in r.items() if not k.endswith('_ms')}
            for r in map(json.loads, path.read_text().splitlines())]
for phase, name in zip('bdf', ('context','history','retained')):
    expected = results(pathlib.Path('docs/step7s5f') / (name + '.jsonl'))
    for label in ('after','export'):
        assert results(pathlib.Path(sys.argv[1]) / (label + phase + '.jsonl')) == expected
PY
```

Standalone vocabulary and policy probe from the repository root, with the same `py` variable.

```sh
AKANE_NEXT_L2_CONCURRENT=false "$py" - <<'PY'
from app.ai.background.l2_memory import mac_memory,local_native_memory,check_model_holders
from app.core.config import SETTINGS as s
from app.ai.contracts import InteractionRequest, ContextRecord, DelegationRequest, ReasoningContext
from app.ai.conversation.model import ContextBudgetExceeded
from scripts.evaluate_step7s5b import InteractionModel,vocabulary,TurnCancellationOwner,BackgroundLimits,_fit_automatic_finding
from uuid import uuid4
for name,path in s.model_files(): check_model_holders(path,name=name)
print(mac_memory(),local_native_memory(s.next_l1_model_path,s.next_l2_model_path,4096,2048))
request=InteractionRequest(uuid4(),uuid4(),'Compare the revised costs.',control_mode='final',acknowledge_work=True)
with vocabulary('L1') as m:
 engine=InteractionModel(m,decision_protocol='spoken')
 p,_=engine._assemble(request,())
 print('base,ack',len(m._llm.tokenize(engine._identity.encode(),add_bos=False,special=False)),len(p.tokens),p.max_tokens)
 assert p.max_tokens==64 and request.text in p.text
with vocabulary('L2') as m:
 token=TurnCancellationOwner().begin(request.turn_id)
 for size in (100,700,1800):
  text='Compare'+' 東'*size
  task=DelegationRequest(request.turn_id,request.conversation_id,request.turn_id,text,source_context=(ContextRecord(text,(request.source,)),))
  try:
   p,_=_fit_automatic_finding(m,task,BackgroundLimits(max_output_tokens=256,max_seconds=120),ReasoningContext(),deliberate=True,bounded_reasoning=True,cancellation=token)
   print(size,len(p.tokens),p.reasoning_tokens,p.max_tokens,p.reasoning_seconds)
   assert text in p.text and len(p.tokens)+p.reasoning_tokens+256<=2048
  except ContextBudgetExceeded:
   print(size,'rejected')
PY
```

## Independent verdicts

| Area | Verdict | Evidence |
| --- | --- | --- |
| Issue register completeness | PASS for reviewed scope | 30-row crosswalk and source review, incomplete A draft explicit |
| Engineering baseline reproducibility | PASS WITH LIMITATIONS | Fresh exports, extra workspace dependencies inventoried |
| Workspace test coverage | PASS | Fresh 981 and 16 |
| Clean-checkpoint test coverage | PASS WITH LIMITATIONS | Fresh 240 plus three conditional tests, 243 with vocabularies and 16 Node |
| Historical frontend regression | PASS | Original failure and repaired 18-test comparison on committed UI |
| Current task authorization | PASS | Controlled host, exact source and forged-binding tests |
| Profile isolation | PASS | Fresh foreign publication, selection and pin denials |
| Session incarnation protection | PASS | Fresh replacement, epoch and revision tests |
| Historical source integrity | PASS within local consistency model | Fresh source modification, ordered subset and scoped digest tests |
| Deletion and invalidation | PASS WITH LIMITATIONS | Fresh withdrawal, supersession and deletion tests. L01 applies to older data. |
| Analytical dependency validation | PASS | Fresh cyclic and transitive denial across sessions |
| Delivery lifecycle | PASS | Fresh controlled companion and historical E/F journeys |
| Durable consumption | PASS | Atomic assistant marker, retry and explicit selection tests |
| Restart recovery | PASS | Pending recovery, consumed recall and revocation fixtures |
| Context fitting | PASS on tested boundaries | Fresh actual templates, oversized inputs and post-task correction cases |
| Structured generation | PASS | Strict parsing, Qwen vocabulary mask, deterministic stop and cancellation tests |
| Native ownership | PASS within sequential scope | Fresh deterministic leases and restoration, historical weighted evidence only |
| Configuration consistency | PASS | Fresh settings, headers, preference and disable-override checks |
| Existing retrieval regressions | PASS | Fresh B, D, F rows match, known crate miss remains |
| Maintained production regressions | PASS | Fresh full suites and isolated source export |
| Implementation simplicity | PASS | Existing reader, lock, scheduler and fitting loop, no new service |
| Readiness for 7S5G.2 | PASS | Engineering blockers closed on exercised paths. G.6 owns end-to-end requalification. |

## Continuation

**Stop here.** Start G.2 from this checkpoint with R01–R03. Freeze fresh routing cases and expected actions before scoring. Include explicit background requests with approvals, opt-outs, short technical help, missing bids, pending versus failed retries, historical recall and changed requirements. Record the fitted evidence, first free decision, actual admission and public completion separately. Keep the exact-repeat controls, explicit disable, native settings and sequential guards. Do not use an answer's correctness as a routing score.

G.3 owns selection, windows and evidence conflicts. G.4 owns worker versus synthesis fidelity, especially J04. G.5 owns action claims, attribution, uncertainty and internal labels. G.6 owns uninterrupted representative native journeys, final regressions and full issue disposition.

Keep 7S6A architecture baseline, B obsolete removal, C/D/E L1/L2/L3 consolidation, F native, G app/configuration/UI and H directory and regression qualification. Carry storage compatibility to E and the local suite inventory to H. Then 7S7 comprehensive natural conversation and 7S8 memory and heterogeneous inference, including lock duration, retrieval and archive scaling, allocation, KV cache, compute buffers, embedding acceleration, ANE feasibility and concurrency. Keep the model pair and provisional 12–13 GiB combined admission target subject to measurement for the proposed daily-use text milestone. Follow with Phase 8A streaming STT/TTS, 8B interruptible duplex, 8C voice and avatar, then 7C authorized agentic tools, workspace and repository reasoning, and Phase 9A perception, 9B gaming, 9C proactive intelligence and 9D integrated autonomy.
