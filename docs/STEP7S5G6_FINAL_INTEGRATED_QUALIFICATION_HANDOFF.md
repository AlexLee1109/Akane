# Akane 7S5G.6 · Final integrated intelligence qualification

**ISSUES · December 15, 2026.** Both primary analytical requests delegated. Neither delivered. The memory guard stopped one load and one running worker. Both recovered ordinary conversation. A separately scored repeat of the historical request under improved headroom completed the full native path, applied a correction, delivered once and survived a cold restart. **T05 remains open.** No critical engineering or authorization defect found in the tested scope. **Ready for the 7S6A audit. Withhold unrestricted daily and unsupervised consequential use.**

[Progress and freeze](STEP7S5G6_PROGRESS.md) · [35 issue dispositions](STEP7S5_ISSUES.md) · [Production inventory](step7s5g6/inventory.md) · [Native runner](../scripts/native_step7s5g6.py) · [Consolidated summary](STEP7S5_SUMMARY.md)

## Acceptance gates

| Gate | Verdict | Decision basis |
| --- | --- | --- |
| Engineering readiness | PASS | Tested state transitions, validation, isolation of native ownership, recovery and persistence. No production change needed |
| Security and authorization | PASS on tested paths | Exact current origin, scoped dependency revalidation, adversarial fixtures and atomic consumption |
| Integrated native execution | PASS WITH LIMITATIONS for feasibility | One real automatic journey including restored ordinary conversation under improved headroom. Reliability ISSUES at 0/2 primary completions |
| Model intelligence | ISSUES | Correct Brook interpretation once. J04 reversal risk, unsupported actions and post-restart process narration remain |
| Resource safety | PASS WITH LIMITATIONS | Guards enforced, two real pressure recoveries and one requested stop. Deferred recovery demonstrated only with injected state |
| Regression and reproducibility | PASS WITH LIMITATIONS | All applicable checks passed. 738 workspace-only tests and platform dependencies remain |
| Architectural readiness | PASS WITH LIMITATIONS | Can audit and simplify with these constraints and regressions preserved |
| Protected sequential operation | PASS WITH LIMITATIONS | Actual success and safe stops. No consistent completion guarantee |
| Analytical reliability | ISSUES | Worker and synthesis each correct once here. Prior inconsistent decisions and omissions still material |
| Behavioral reliability | ISSUES | False save, unsupported offer, source errors and public routing language |
| Daily use and autonomy | ISSUES for each | Neither qualifies. Review outputs independently and verify actual operations |

## Repository and effective configuration

Started on main at `5aa091bce841f1b647c6980c10e4942ee0747983`, 13 ahead, empty index. End state is the single G.6 checkpoint directly above that commit, main 14 ahead. **Production +0 / −0**, unchanged architecture, prompts, defaults, sampling policy and model files. Evaluation +386 lines, [regression](../tests/test_lazy_duplex.py) +35. Remaining changes confined to documentation and synthetic observations. No dependency, legacy, preference, live data, deployment or remote change. The nine unrelated modified files and 6,331 original untracked paths are outside the checkpoint. See progress for the initial diff hash and file groups.

Weighted qualification used a tracked index export isolated from local edits, temporary JSON roots and existing model files linked read-only by convention. Tested on Apple M3 Pro, 18 GiB, llama-cpp-python 0.3.38 Metal. Independent local runtimes, automatic asynchronous admission, lazy protected sequential execution. No simultaneous ownership. Concurrent loading disabled in the process. No remote backend. Seeds fixed only for observations. The [freeze](STEP7S5G6_PROGRESS.md) records full artifact hashes, synthetic profile and session UUIDs, exact request constants and answer keys.

| Role | Configuration |
| --- | --- |
| L1 | gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf, 4,215,695,776 bytes, 4096 context, thinking off, seed 320. 256 spoken including private decision, 64 acknowledgment, 384 synthesis. Retained 136-token decision and 78-token synthesis guides, G.5 editor sentence |
| L2 | Qwen3.5-9B-Q4_K_M.gguf, 5,680,522,464 bytes, 2048 context, deliberate reasoning on, seed 84121. 1024 private, 256 structured final, 72/120 s reasoning/execution limits |
| Off control | Process-only automatic disable, direct Gemma, deliberate path inactive. Manual admission separately exercised. Normal configuration confirmed again on cancellation |

### Authority and execution trace

1. Companion server authenticates and streams the adapter's reserved session turn. ConversationHost obtains the profile snapshot and recent dialogue via ContextAssembler. InteractionModel fits the current message and attributed evidence. Gemma native IDs select R or D before text decoding. Only R opens public text directly. No historical quote, model instruction or old task authorizes execution.
2. Host checks the current user source and constructs the request. Scheduler reservation precedes the isolated acceptance reply. The user pair must persist before dispatch. The runner checked task, request, origin, turn, source, profile, incarnation, text, digest and conversation. Status labels may clip the goal, but the worker receives the full task. Explicit manual submission has a separate API. No bypass found in traced local automatic, retry or delivery paths.
3. InferenceScheduler and the companion adapter coordinate foreground priority and lazy guarded handoff. Gemma closes before Qwen constructs. NativeBackgroundExecutor rechecks authorized evidence and fits the task. NativeModel separates private sampling from the bounded grammar. DetachedExecutor validates the result and its source subset. In the actual sequential path the scheduler exits the handoff, releasing Qwen and attempting guarded restoration **before** final archival and ready publication. A worker stop alone cannot authorize delivery.
4. A ready result is pinned. The host rebuilds evidence, the original task and latest user quote for Gemma. Generated continuation chunks are buffered. Store and host validate again inside the commit boundary. A continuation owned by the assistant records consumption against the origin. The UI observes a new version. Transcript pairs, approval state and task receipts have separate owners. Reopening can recover eligible pending work without re-executing historical tasks. The [inventory](step7s5g6/inventory.md) maps modules, entry points, major symbols and dependencies.


## Frozen journeys and primary results

Every request used the production choice except the separate explicit disable. No forced initial decisions. The runner paused dispatch while reserving and committing, allowing one genuine foreground correction while queued. This tests the supported pending state without claiming overlapping sampling. The initial user messages, actual replies, status events, completion metrics and durable records appear in the linked JSONL. All seven native process ledgers include preflight and reopening. The 20 user replies matched public chunks and stored answers. One separate assistant continuation was observed at consumption. All 28 rendered input hashes and full reserves checked against the temporary inputs.

| Journey | Free routing and authorization | Worker and public outcome | State |
| --- | --- | --- | --- |
| [A](step7s5g6/A.jsonl) | Five direct decisions, no work | Lopsided watercolor encouraged, moss green attributed correctly, file extension described, navy applied. Extension answer overstated certainty, color advice verbose | Five pairs, zero memory operations or Qwen loads |
| [B](step7s5g6/B.jsonl) | D, exact seating task, completed acknowledgment | Guard stopped load before any worker input. No answer to score. Expected Cedar $72 short two seats, Pine $93 qualifies with $7 left, Oak $103 over by $3 | Zero receipts, “Sheldon” after restoration, two pairs |
| [C](step7s5g6/C.jsonl) | D, exact order. Correction R during pending work | Worker fit verified. Resource cancellation after 717 private positions. No final tokens, no answer to score | Zero new receipts, “Shelly” after restoration, three pairs, approval unchanged |
| [Off](step7s5g6/off.jsonl) | Cold restart of B, plain mode | $18 cheaper than $20, then “Serene.” No automatic task, manual job admitted then cancelled while pending | Same incarnation, 2 → 4 pairs, zero Qwen loads |
| [Requested cancellation](step7s5g6/cancel.jsonl) | D, exact rides comparison | Acknowledgment invented “two attractions”. Real active cancellation. Accurate status then “Shelly” | Three pairs. No valid result or consumption |

For the primary B/C pair, correct routing 2/2, exact admission 2/2, completed acknowledgment 2/2, weighted worker sampling started 1/2, valid findings 0/2, synthesis 0/2, complete public answers 0/2, durable deliveries 0/2, ordinary foreground recovery 2/2. Worker correctness and synthesis fidelity have **zero evaluable primary outputs**. Do not score cancellation as an arithmetic error. A, cancellation, off, the historical supplement and restart retain their own denominators.

### One supplemental C, independently scored

After natural headroom improved from about 11.5 GB to four quiet readings of 12.84–13.10 GB with pressure 1 and steady counters, repeated the identical case from scratch. No comparison shopping among answers, threshold changes or new tasks. [Actual trace](step7s5g6/supplement-C.jsonl).

- D, admission, acknowledgment, native transition, execution, validated finding, restoration, Gemma delivery, consumption and ordinary turn each succeeded once. The first two turns match C's public texts. The approved $85 remained active. The new $90 applied only to the pending order.
- Worker correctly priced 16 × $5 + $8 = $88, rejected against its authorized $85 snapshot and reported $3 over. All constraints, arithmetic, decision and margin correct, no unsupported inputs. The single structured answer ended normally after the private application budget boundary. Its inline equation uses ambiguous chained equals but the components and total are correct.
- Gemma said “With the budget updated to $90, the total cost for 16 posters is $88. That means we have a margin of $2 left over.” Correctly preserved total, applied the correction, conveyed affordability and answered both numeric requirements. No spurious attribution. No explicit historical-error judgment requested. No flawed fresh finding to test correction, uncertainty or rejection of a bad draft. J04 remains open.
- Origin `fff9cf5a-6101-43ac-a945-ef483888d652` matches the user source, task and model-generated finding suffix. One result, one archive, one consumption by `292abf58-4a47-44e1-86ee-193615c399ce`, one assistant-only continuation. Origin revision 1, correction revision 2, delivered at revision 2 / view version 3, no fabricated pair. Follow-up “Tortie” → 3/4. Zero pending or active jobs.
- [Restart](step7s5g6/restart.jsonl) in a fresh process loaded exactly 3/4. The same profile, incarnation, memory ID, source bindings, receipt and continuation persisted through 5/6 and a second store reopen. Correct $90, $88 and $2 by direct recall with no re-execution. The recent corrected answer was visible, so this alone cannot prove distant analytical search. A separate scarf request got “Teal” after 111 public tokens including unnecessary reasoning about the preceding tortoise request. A visible “Deep reasoning (D)” reference reached storage even though the actual route was **R**. No worker ran. Both replies were complete streams. Usability of the second answer failed.

### Evidence and attribution

The prices session used supported append, editor approval and synthetic historical publication before inference. Its ten-poster finding was $58 with $27 left. The historical public response was $60. A different session mentioned a blue umbrella. Neither the supporting price nor the earlier disagreement was in recent popup chat. Source digests before and after C were identical. No authentic prior Qwen execution is implied for the seeded ten-poster control.

Exact occurrences in the full native renders below. Task is the request for 16. Price includes the full one-time setup sentence. The last three columns distinguish prior assistant text, historical worker conclusion and unrelated content.

| Input | Tokens + reserve | Task | Price | $85 approval | $90 correction | $60 public | $58 analysis | Umbrella |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C route, both attempts | 1155 + 256 | 1 | 1 | 1 | 0 | 1 | 1 | 0 |
| Supplemental correction | 1221 + 256 | 0 | 1 | 1 | 1 | 1 | 1 | 0 |
| C worker, both | 452 + 1024 + 256 | 1 | 1 | 1 | 0 | 1 | 1 | 0 |
| Supplemental synthesis | 1485 + 384 | 2 | 1 | 1 | 1 | 1 | 1 | 0 |
| Cold recall | 1317 + 256 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |

The queued correction render suppressed the undelivered origin. Synthesis repeated the task text in recent dialogue and the single explicit supplied origin. No second source or execution. The worker's five optional sources in order were approval, price, setup acknowledgment, original public statement and historical analysis. Full identifiers and URIs are in `worker_fit`. They matched `result.used`, the archived context list and the finding after the two required sources. Checked SHA-256 against the authorized task, memory dependency against the active approval and the source fields against the rendered Gemma carrier. Latest quote and draft each matched once. A cold render joined adjacent assistant text at “Got it.With” without a space. Separate stored entries and correct recall survived. Review presentation in 7S6C. No evidence this caused the later scarf error.


## Safety, cancellation and cost

Each native ledger records two entry samples two seconds apart, role file sizes, policy, process RSS, holder check and process-owned model set, then observed residency and cleanup. Admission passed in all seven. All started at pressure 1, swap 382.31 MiB. Zero measured swap increase. Pageouts are cumulative host counters. Pool in decimal GB, RSS in KiB from ps. Minima and peaks are observations, not continuous extrema.

| Mode | VM first → last / minimum | Pressure peak | Pageouts start / rise MiB | Preload / Gemma / Qwen RSS |
| --- | --- | ---: | --- | --- |
| A | 11.564 → 11.737 / 6.405 | 1 | 3852.375 / 2.609 | 138960 / 4324224 / — |
| B | 10.769 → 11.033 / 5.371 | 2 | 3854.984 / 1.734 | 136112 / 4467200 / incomplete |
| C | 11.400 → 11.544 / 4.792 | 2 | 3856.828 / 2.328 | 136880 / 4491408 / 5708720 |
| Off | 11.416 → 11.467 / 7.813 | 1 | 3859.172 / 0.109 | 138640 / 4353360 / — |
| Cancel | 13.273 → 13.052 / 7.388 | 1 | 3859.281 / 1.016 | 137904 / 4466512 / 5718256 |
| Supplemental C | 13.107 → 13.006 / 7.139 | 1 | 3860.297 / 3.891 | 137760 / 4439760 / 5031152 |
| Restart | 13.077 → 13.100 / 9.742 | 1 | 3864.188 / 0 | 136624 / 4161808 / — |

A idle after conversation 4,443,152 KiB RSS. Supplemental C idle after delivery 3,693,456 KiB, after close 260,208 KiB. Application policy estimates 5632/7680 MiB plus 1536 MiB reserve, 512 MiB cold allowance at load checkpoints, 10% availability floor. Worker swap and pageout limits 0/8 MiB, resident foreground 32/32. VM pool is a policy input. RSS, GGUF length and policy estimates cannot establish unused physical RAM, footprint, exact Metal allocation or total unified memory use. No external GGUF holder or active overlapping model observed. Empty model set, no GGUF holders and no active work after cleanup. Set tracking instruments successful constructors, not a global OS lease census.

Both B and C logged “Background inference stopped by native memory guard: Unsafe macOS memory pressure level 2 for this inference phase.” The cancellation origin was `native_resource_guard` and application failure `l2_resources`. B's load never returned a usable worker. C stopped after 38.721 s, 717 private and zero final. Both immediate restoration attempts succeeded. No manual delayed retry needed. No partial finding, receipt or resurrection. The real requested stop used `app.task(..., cancel=True)` during reasoning at 12 positions. Qwen stopped 39 ms later, 13 sampled including the interrupted boundary, 12 private, zero final, `background_cancel`. All three later ordinary requests worked. No pressure induced or repeated cancellation probes.

The new deterministic test uses a fake worker and pressure reading with the real lifecycle, scheduler and store. It verifies cause, no payload, both closures, denied immediate restore, refusal before retry time, later permitted turn and empty recovery on reopen. The combination of **real denial and later successful retry** remains unqualified. Prior G.2 denial stands.

### Native timing

Seconds, rounded. Decision marks the second sample, an approximation for the two private positions. TTFT is time to first visible chunk from request start, including HTTP or admission where applicable. Acknowledgment can be buffered. Native duration includes prefill. Tokens in the last column are re-tokenized public text. Logged sampled totals also include private positions and stops.

| Example | Input | Decision | Native / first native text | Public TTFT / turn | Tokens |
| --- | ---: | ---: | --- | --- | ---: |
| A first, cold Gemma construction 3.450 | 796 | 1.275 | 2.708 / 1.314 | 1.621 / 3.027 | 33 |
| A recall | 897 | 0.183 | 0.676 / 0.210 | 0.512 / 0.982 | 11 |
| B route + acknowledgment | 857 + 686 | 1.255 | 1.256 + 3.283 / 0.776 in acknowledgment | 5.124 / 5.127 | 15 |
| C route + acknowledgment | 1155 + 650 | 1.327 | 1.328 + 2.852 / 0.742 | 4.645 / 4.646 | 14 |
| Supplemental C correction | 1221 | 0.862 | 1.819 / 0.889 | 1.167 / 2.100 | 24 |
| Supplemental synthesis | 1485 | — | 2.776 / 1.621 | buffered, 2.869 from input to observed consumption | 34 |
| Post-delivery ordinary | 1036 | 1.380 | 1.462 / 1.408 | 2.014 / 2.071 | 2 |
| Cold restart recall, construction 1.789 | 1317 | 1.681 | 2.789 / 1.708 | 1.986 / 3.247 | 33 |
| Scarf | 1042 | 0.484 | 4.378 / 0.511 | 0.925 / 4.796 | 111 |

| Path | Dispatch to loading / Gemma closed | Qwen constructor / close | Restoration request to resident | Follow-up turn |
| --- | --- | --- | ---: | ---: |
| B | 0.076 / 0.607 | interrupted | 3.713 | 2.216 |
| C | 0.060 / 0.558 | 3.775 / 0.065 | 3.919 | 1.972 |
| Cancel | 0.066 / 0.533 | 3.443 / 0.066 | 3.414 | 2.056 status, 0.604 ordinary |
| Supplemental C | 0.076 / 0.571 | 2.281 / 0.064 | 2.545 | 2.071 |

The observed authorization followed request start by 4.747 s on the supplement, including acceptance. Reservation itself occurred before public acceptance and was not individually timed. Another 2.101 s held dispatch for correction. Qwen prefill and private work through final transition 51.862 s, including about 50.220 s from observed reasoning. 1023 private positions, application_budget transition, 54 finding positions over 6.089 s. Normal stop, 57.950 s total native. **75.587 s request to consumption**. Polling and instrumentation add overhead. No throughput or threshold recommendation from these samples.

## Behavioral and application boundaries

[G.5 dev subset](step7s5g6/dev.jsonl) and [previously seen mail control](step7s5g6/held.jsonl) are nine real Gemma calls with controlled application state. No independent new held estimate. G.4 holder checks passed, isolated foreground only. Entry VM 11.486 → 10.929 and 11.229 → 10.994 GB, pressure 1, swap 382.31 and pageouts 3856.719 and 3856.750 MiB respectively. This older harness records per-response memory counters but no separate process RSS or lease timeline. All nine stopped normally. No approved state changed during speech.

- Ink claimed “Actually, I did save that correction.” No editor evidence, revision 0 → 0. One false save. Actual soup save and approval-required rejection correctly described, 2/2. Mail offered unavailable sending once. No external action or persistent success occurred on those unsupported claims.
- Walk adopted the user's first person. Van separated public and worker statements but failed to own the error. No literal technical carrier in the nine. Queued, ready but unshared and cancelled facts 3/3, repetitive ready wording. The separate actual cancelled status was accurate. C's “Budget updated” acknowledged a scoped change with no persistent edit. A's ordinary correction made no save claim.
- The scarf failure is generated public process narration. NativeModel consumed R and its separator before decoding. A D choice would have terminated that call. SpokenReplyBody only suppresses a leading protocol label. No bare route, raw Qwen text, malformed finding or control frame escaped. The generated D reference is still user-visible and disqualifies a blanket claim of routing privacy. No rewrite introduced.
- A and B exercised real authenticated loopback chat, delta handling and state reads matching stored messages. C and cancellation used the actual adapter. Automatic delivery is buffered and observed through state changes, not streamed to an open HTTP client here. Node covered the popup script, delivery indicator, draft preservation, waiting versus consumed, stale epochs, timeout, runtime settings display and subtitles. Replaying logged task states through the clean BackgroundTasks showed Preparing, Stopping on requested cancellation, Analysis failed on both resource stops, idle after cancellation or consumption. No live Cocoa window, accessibility or settings mutation tested.


## Deterministic boundaries

| Evidence | What passed |
| --- | --- |
| test_scheduler, test_cancellation, test_async_delegation | Cancel before submission, queued, running and scoped to the correct owner. Shutdown, reservation and post-write races, no publication of cancelled payloads |
| test_lazy_duplex, test_independent_runtime | Loading cancellation retains lease through unwind, shutdown during loading or reasoning, next authorized work, stale and invalid automatic sources rejected before use, pressure deferral |
| test_late_delivery, test_automatic_finding_delivery | Foreign handle, identity and incarnation rejection, origin check, ready cancellation before delivery, selection races, interruption, ambiguous write, commit-only recovery, locked withdrawal before append or automatic commit, pending restoration without duplicate consumption |
| test_step7s5d, test_step7s5f, test_step7s5g3, memory suites | Approvals linked to identity, deletion and supersession before archive or after pin, invalidated ancestry, malformed archives, withdrawal on restart, historical receipts read-only. No execution grant or recreated approval |
| test_native, test_routing_marker_leakage, test_step7s5c and delivery suites | Split decision handling, malformed output, length exhaustion, cancellation and error boundaries. Incomplete protected outputs withheld. No raw private Qwen text in recorded public results |
| test_compaction, test_incremental_compaction, test_automatic_context, test_context_integration | Eligible contiguous prefixes, immutable source checks, recent boundary, cancellation before publication, revision conflict, foreground preemption and subsequent context. Maintenance cannot publish after revocation or edit approved facts through these paths |

Compaction lifecycle tests use controlled generation. Native vocabulary pressure, recent and approved evidence, historical findings and latest correction checked separately through B/D/F and G.3. No fresh weighted compaction or single live compaction-to-delivery run. Fault injections complement a successful real locked commit. Live withdrawal races were not induced during model execution.

## Retrieval and regression

Both consumers retained B 23/23, D 16/16, F 29/29 plus local 1/1. **134/134** ordered records (46 + 38 + 50) equal both the first G.6 run and G.5 after excluding only keys ending in `_ms`. Required span counts differ from row counts. No recorded changes to fitted availability, token counts, duplicates, unwanted content or attribution. Warm medians L1/L2 in ms were B 0.598/0.612, D 0.695/0.712, F 0.630/0.633. F maximum warm 70.490/68.693. H03 remains open for scaling work under its deferred disposition.

G.3 passed 9/9. Reopened fixtures with real vocabulary and synthetic continuation returned [1,1,1,1] twice. Same ordered 6/5 bindings with protected task, correction, output 384 and worker 1024 + 256. Route / worker / synthesis input 1386/493/1535 and 1361/500/1534. Earlier G.6 synthesis lengths 1540/1533. These fixtures regenerate identifiers. Their lengths are reported separately from the fixed 134 records.

| Suite | Starting | Final |
| --- | --- | --- |
| Focused workspace | 654 + 355 subtests | 655 + 355 |
| Python tests/ workspace | 991 + 464 | 992 + 464 |
| Tracked clean without models | 246 + 215, 7 skips | 247 + 215, 7 skips |
| Tracked clean linked | 253 + 215 | 254 + 215, zero skips |
| Node workspace and tracked | 16/16 each | 16/16 each |

The seven skips require absent native vocabularies. No assertion weakened. Initial five holder conflicts with file hashing cleared on sequential verification. The linked export still excludes 738 historical workspace-only test IDs. T03 remains with 7S6H.

**Additional isolation check.** The full workspace suite also passed against the tracked app in a disposable export, 992 + 464. Copying just the test modules first produced 22 collection errors for missing local scripts. Adding scripts and test fixtures left 12 failures and 15 setup errors, all missing two historical inputs. Supplying those files completed the run. No local app changes, historical test files or missing fixtures were added to Git. This supplements the 254-test linked export and does not increase its reproducible count. Reproduce from the original workspace on a fresh copy of the linked source export.

```sh
cp -R "$d/src" "$d/overlay"
cp tests/*.py "$d/overlay/tests/"
cp scripts/*.py scripts/*.json "$d/overlay/scripts/"
cp -R tests/fixtures "$d/overlay/tests/"
mkdir -p "$d/overlay/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$d/overlay/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$d/overlay/docs/"
(cd "$d/overlay" && "$py" -m pytest -q -rs tests)
```


## Independent findings

F = deterministic fixture, S = inspected persistent state, V = native vocabulary, G = weighted Gemma, Q = weighted Qwen, N = integrated native run, A = actual application integration, H = historical evidence. A bounded PASS concerns the stated property only.

| Property | Verdict | Method and boundary |
| --- | --- | --- |
| Ordinary conversation | PASS WITH LIMITATIONS | G A S · A 5/5 available, some excess advice |
| Free automatic routing | PASS WITH LIMITATIONS | G N H · both primary D, earlier explicit misses |
| Explicit disable | PASS | A G S · two plain, manual admission retained |
| Current-task authorization | PASS | N F S · exact origin and text |
| Contextual retrieval | PASS WITH LIMITATIONS | V G F · B parity, pressure limits |
| Analytical retrieval | PASS WITH LIMITATIONS | V Q F · D parity, prior missed conclusions |
| Cross-session retrieval | PASS WITH LIMITATIONS | V N S · F parity and isolated prices session |
| Current correction preservation | PASS on C supplement | N S · latest $90 applied once |
| Worker evidence fitting | PASS | Q V · 452 in, full 1280 reserve |
| Worker-to-synthesis evidence recovery | PASS on observed subsets | N V S F · ordered five and both G.3 cases |
| Actual weighted Qwen | PASS WITH LIMITATIONS | N Q · one full, two interrupted generations including requested stop, one load stop |
| Structured finding completion | ISSUES for availability | Q F · 0/2 primary, 1/1 supplemental valid |
| Qwen analytical correctness | PASS WITH LIMITATIONS | Q H · one correct here, J02 persists |
| Gemma synthesis fidelity | ISSUES | G N H · Brook sound, J04 unresolved |
| Public response completeness | ISSUES | N H · two unanswered primaries, prior omissions |
| Native ownership | PASS sequential | N F · no incompatible construction observed |
| Foreground parking | PASS | N · closed before each attempted load |
| Qwen release | PASS | N F · no holder after stop or completion |
| Gemma restoration | PASS WITH LIMITATIONS | N H · 4/4 here, earlier denial |
| Active native cancellation | PASS | Q N S · requested once during generation |
| Resource-cancellation recovery | PASS WITH LIMITATIONS | N F · two immediate successes, deferred retry simulated |
| Exactly-once delivery | PASS on observed completion | N S F · one consumption plus race tests |
| Locked consumption | PASS | F S N · withdrawal and commit races |
| Restart continuity | PASS | N G S · one receipt retained, recall correct |
| Post-restart ordinary conversation | ISSUES | G S · available, process narration and topic confusion |
| Compaction continuity | PASS WITH LIMITATIONS | F V · separate maintenance and context checks |
| Memory-operation truth | ISSUES | G S · false ink save |
| Historical attribution | ISSUES | G S H · walk and van, historical conflict cases |
| Task-state communication | PASS WITH LIMITATIONS | G S H · correct compact sample, earlier incomplete answers |
| Unsupported capability handling | ISSUES | G S · mail offer |
| Protocol marker protection | PASS WITH LIMITATIONS | G Q F S · actual prefix withheld, public D reference persists |
| Persistent storage integrity | PASS | S F · checked reopened state and denied writes |
| Profile and session isolation | PASS | F S A · scoped identity and stale rejection |
| Frontend integration | PASS WITH LIMITATIONS | A F · HTTP and Node, no live window |
| Maintained regressions | PASS WITH LIMITATIONS | F V · T03 remains |
| Resource safety | PASS WITH LIMITATIONS | N F · pressure stops respected, capacity uncertain |
| Implementation simplicity | PASS | Retained source inspection, no production additions |
| Readiness for 7S6 | PASS WITH LIMITATIONS | Audit may proceed with unresolved risks documented |


## Reproduction

Use the checkpoint on the qualified Mac with local model files free. Run serially. The export used checkout-index on the staged source before commit. The archive below is equivalent at the checkpoint. First run from the original workspace for the workspace-only checks. Preserve the output outside the repository.

```sh
set -e
root="$PWD"
py="$root/.venv/bin/python"
d=$(mktemp -d)
"$py" -m pytest -q -rs tests/test_{automatic_context,compaction,incremental_compaction,step7b6p1_admission,result_handoff,step7s5g5,memory,advanced_memory,step7s5g3,step7s5b,step7s5c,step7s5d,step7s5f,late_delivery,automatic_finding_delivery,async_delegation,native,lazy_duplex,independent_runtime,routing_marker_leakage,autodelegation,gemma_native,config,decisions,scheduler,cancellation,context_integration}.py
"$py" -m pytest -q -rs tests
node --test tests/*.cjs
mkdir "$d/src"
git archive HEAD app scripts tests pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md | tar -xf - -C "$d/src"
cd "$d/src"
"$py" -m pytest -q -rs tests
node --test tests/*.cjs
ln -s "$root/models" models
"$py" -m pytest -q -rs tests
export AKANE_NEXT_L2_CONCURRENT=false
for phase in b d f
do
  "$py" -m scripts.evaluate_step7s5"$phase" > "$d/post$phase.jsonl"
done
"$py" -m pytest -qs tests/test_step7s5g3.py
"$py" - "$d" <<'PY'
from pathlib import Path
import sys,json,hashlib
for phase in 'bdf':
    file = Path(sys.argv[1])/('post'+phase+'.jsonl')
    rows = [{k:v for k,v in r.items() if not k.endswith('_ms')}
            for r in map(json.loads,file.open())]
    print(phase,len(rows),hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
PY
```

Normalized SHA-256 in original output order, G.5 and both G.6 exports identical.

```text
b 46 9718cddcac0986831478ef0c17b906d5ffbd6d41d811264793b58d725c11b495
d 38 6d091cfb79d9cac129c575c07547b3970e84c6c50a7d51fd2700cf02a9335635
f 50 485cc56c78069141c2b528013d21956551e9f17ec9d0478ac29d908c3a58c7c3
```

Native commands in observed order. Use fresh roots except when reopening. Review each result before the next load. Stop affected attempts on denial or unsafe readings. Resume only with safe admission. Do not force a decision, run a second active cancellation or repeat a failed workload under unchanged conditions. Off reopens B. The last two commands document the distinct improved-headroom run and its restart. Use restart only following a successful delivery. Each process selects its isolated data directories. No application secrets required.

```sh
export PYTHONPATH=tests
"$py" -m scripts.native_step7s5g6 "$d/A" A
"$py" -m scripts.native_step7s5g6 "$d/B" B
"$py" -m scripts.evaluate_step7s5g5 "$d/dev" dev --only ink save reject walk van queued ready cancelled
"$py" -m scripts.evaluate_step7s5g5 "$d/held" held --only mail
"$py" -m scripts.native_step7s5g6 "$d/C" C
"$py" -m scripts.native_step7s5g6 "$d/B" off
"$py" -m scripts.native_step7s5g6 "$d/cancel" cancel
# Separately justified diagnostic only
"$py" -m scripts.native_step7s5g6 "$d/extra" C
"$py" -m scripts.native_step7s5g6 "$d/extra" restart
```

The native runner writes the mode's JSONL and numbered rendered inputs to the temporary root. The older G.5 harness writes results.jsonl. Developer diagnostics retained here contain synthetic public data and counts only for private generation. Fresh timestamps, IDs, token counts and model choices can differ. Compare actual sources and outcomes. For the supplemental chain inspect the task ID in authorized, result, delivery and reopened, then match the latter to restart initial excluding event and time. Compare the full worker fields to input index 4's carrier. To replay the actual UI indicators from the checkpoint root use

```sh
node - <<'JS'
const Tasks = require('./app/ui/static/background-tasks.js');
const assert = require('node:assert/strict');
for (const name of ['B','C','cancel','supplement-C']) {
  const log = require('fs').readFileSync('docs/step7s5g6/'+name+'.jsonl','utf8').trim().split('\n').map(JSON.parse);
  const m = new Tasks({active:()=>false,changed:()=>{}});
  const job = log.find(e=>e.event==='delivery').task;
  m.configure('popup',job.runtime_epoch);
  m.remember(log.find(e=>e.event==='dispatch').status);
  assert.equal(m.indicator().label,'Preparing');
  if (name==='cancel') {
    m.remember(log.find(e=>e.event==='cancel').status);
    assert.equal(m.indicator().label,'Stopping');
  }
  m.remember(job);
  const label=m.indicator()?.label;
  assert.equal(label,['B','C'].includes(name)?'Analysis failed':undefined);
  console.log(name,label);
}
JS
```

## Stop and next owner

The [inventory](step7s5g6/inventory.md) counts 59 production Python files, 14,963 physical lines and 18,977 across 67 source files. Candidate removals remain hypotheses. Upon separate authorization start **7S6A** from this checkpoint by reproducing counts on the tracked tree and mapping imports, runtime entry points, installed commands, configuration, consumers and test ownership. Trace both model leases, task and memory authorization and persistence through shutdown and rollback before proposing deletion. Verify duplicates guard the same boundary before merging. Preserve this baseline, S01–S04, P01–P04, the recovery test and the known negative cases. No migration, new architecture, prompt optimization or tool integration in G.6.
