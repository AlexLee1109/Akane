# Akane · 7S5G.2 automatic delegation and routing qualification

**ISSUES.** Retain B. It fixed three historical routing misses without losing a fresh decision and saved seven input tokens. The original already scored 19/19 development and 11/11 held. Two live analytical tasks were admitted. Both reached Qwen on supplemental runs. All five released attempts ended without a finding or delivery. Elevated pressure also prevented one foreground restoration. This is a material integration gap. Do not infer readiness from the semantic score.

| Assessment | Verdict | Basis |
| --- | --- | --- |
| A · Engineering | PASS | Existing protocol, exact task binding, admission, guard and lifecycle regressions preserved |
| B · Security and authorization | PASS on exercised boundaries | No observed unauthorized use or publication, duplicate execution or reactivation |
| C · Integration and regression | ISSUES | Maintained suites passed. Memory pressure interrupted real worker execution. Positive delivery on these tasks remains unverified. |
| D · Model intelligence | PASS WITH LIMITATIONS for routing | B scored 4/4 free controls and 30/30 fresh binary. Single seed, imprecise task-state wording and direct answer errors. |

## Scope and starting point

December 13, 2026. Started on main at `0797f8feacd59f4b3ac2af6e1c9e573f5bff53ef`, nine ahead, nothing staged. Preserved existing changes in app/ai/conversation/native.py, app/companion/{next_adapter,server}.py, app/ui/{assets,popup}.py and app/ui/static/{app.js,index.html,runtime-settings.js,styles.css}. Kept 6,331 pre-existing untracked paths outside the checkpoint. Native results use committed app sources exported separately. The larger workspace is a separate regression environment.

[G.1](STEP7S5G1_ENGINEERING_CLOSURE_HANDOFF.md) closed S01–S04, P01 and T01 with limitations. [A.1](STEP7S5A1_AUTOMATIC_DELEGATION_HANDOFF.md) is the historical authority. The A draft is incomplete. A.1 scored 14/15 development and 10/12 held, 24/27 with its exact-repeat guard, 23/26 free. Reported direct 13/14 includes the guard. Precision 11/12, recall 11/13, explicit new work 4/4. Today's five deliberately difficult [controls](../scripts/step7s5a1_cases.json) are a subset. H09 asks for two headcounts under constraints without explicitly asking for background work. H07 explicitly requests a retry.

## What the host and models do

- In [interaction.py](../app/ai/conversation/interaction.py), native spoken decisions use the identity, runtime fact and [token guide](../app/ai/conversation/decisions.py). Conversation and continuity context fit the available turns and sidecars. The Gemma template adds a private cue immediately after the current user. In the rendered V06 the approved quote is an earlier user statement. V09 has the unverified conclusion and original rates. V12 has a queued receipt. H07 has an abbreviated failed goal, full current requirements and the failed state. The guide remains visible above them. Time stamps can vary between fresh profiles.
- [Native sampling](../app/ai/conversation/native.py) keeps one sampler. R and newline release the constraint into visible dialogue. D and a legal stop request analysis. Body-prefix protection cannot authorize a task. An invalid finish or empty reply fails independently of which token came first. There is no second routing call.
- [Host](../app/ai/host.py) checks the current user source u0, identity, incarnation, revision, supporting sources and admission. With automatic delegation disabled the decision path is off. Short inputs can take plain mode. A D can be denied. Admission reserves work, generates an isolated acknowledgment and releases work after the exchange is saved. [Detached validation](../app/ai/detached.py), [scheduler](../app/ai/background/scheduler.py) and continuity checks cover cancellation, current dependencies, publication, claim and locked delivery. Only a validated structured finding is eligible for automatic synthesis. The assistant continuation and consumption commit together.
- Reserved work is hidden. Up to four visible live receipts carry 96-character goals. Queued, loading and running describe progress. Completed becomes ready pending automatic delivery. Failed and cancelled describe ended attempts. Invalidated work is filtered. Undelivered origins can be suppressed. A short retry may therefore lack essential details. A new request can authorize fresh work using available facts. Consumed evidence may inform the decision without reopening a claim. An exact latest repeat with matching support, adjacent revision and work still queued, loading, running or ready uses plain status directly. Neither this check nor an R on a status question proves the model understood every state.

## Frozen study and measurement

See [progress](STEP7S5G2_PROGRESS.md), [manifest](../scripts/step7s5g2_cases.json), [controlled driver](../scripts/evaluate_step7s5g2.py) and [journeys](../scripts/native_step7s5g2.py). Synthetic statements, approvals, prior exchanges and published findings only. Each controlled case has a fresh session. Remove its synthetic sources before the next case. Use A.1 seed 320 for Gemma and the established 84121 for integrated Qwen. One observation per condition. No alternative seeds, forced choices or held tuning. This is a small paired study. Live timestamps and generation variability preclude exact replay guarantees.

Apple M3 Pro 18 GiB, Metal, llama-cpp-python 0.3.38. Checked model headers, holders, memory entry policy and effective settings. The first entry sample reported pressure 1 and 11,953,668,096 available VM bytes. Protected sequential independent ownership with lazy Qwen. Automatic and async on. Process-only `AKANE_NEXT_L2_CONCURRENT=false` leaves the production concurrency preference enabled. No persistent settings changes.

| Role | Context | Reservations and limits |
| --- | ---: | --- |
| Gemma 4 E4B QAT UD-Q4_K_XL | 4,096 | 499 identity and conversation tokens, thinking off, 256 ordinary, 64 acknowledgment, 384 automatic synthesis |
| Qwen3.5-9B Q4_K_M | 2,048 | thinking on, 1,024 private tokens within 72 seconds, 256 finding, 120 seconds execution |

**A** requires the current request and the declared evidence in the actual first render. Missing evidence would be separated before semantic scoring. **B** scores the first freely sampled R plus newline or D plus stop even if later output fails. Guard and either cases are excluded. **C** checks exact current authority and actual admission. **D** is deliberately unexecuted in controlled rows. Background dispatch is paused and each admitted job cancelled before loading. Ready state is pinned during V19. **E** counts a completed nonempty streamed reply or acknowledgment matching the returned text. Acknowledgment alone says nothing about a later answer. **F** reviews correctness separately. The JSONL rows include the first render SHA-256, input counts by pass, first-pass stop, route, admission, completion and public stream. A failed stream can contain a visible fragment. Only public output and measurement metadata are included, with validated findings in the journeys.


## Why B was selected

The original guide got V01–V19 right but missed three historical decisions with all required inputs present. The Python request followed an unrelated exchange. The full train retry included every quantity despite a truncated earlier label. The two-headcount comparison was complete. In H07 the direct arithmetic was correct. In H09 the failed direct attempt exhausted its allowance. Neither is a successful delegation.

A compressed the guide to 114 tokens and led with direct exceptions. This fixed D03 but made D10 direct and chose an eight-seat room for nine. It lost six development delegations, including the failed and cancelled retries. D03, V05 and V11 included model-generated process commentary. H09, V06, V11, V18 and V20 hit length. Rejected. B groups explicit requests, fresh retries and complex new analysis first. It names failed and cancelled work as ended, keeps familiar technical help direct and retains directions for status, missing inputs and opt-outs. It restored D03, H07 and H09 together while preserving D10, every clear dev route and completion. These comparisons changed whole guides. They do not isolate the effect of individual words.

**Production diff** is six lines removed and six inserted in [decisions.py](../app/ai/conversation/decisions.py), net zero lines. Replaced the previous middle of TOKEN_DECISION_GUIDANCE. Removed no code paths. No new examples, classifiers, parser branches, retries, rewriting, task states, storage, thresholds, backend changes or additional inference. Test and evaluation changes are the manifest and two scripts linked above. No test discovery changes. See [exact alternatives](STEP7S5G2_PROGRESS.md).

| Free sample | Binary | Correct R | Correct D / recall | D precision | Explicit incl retries | Admission incl either | Public incl guard/either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original controls](step7s5g2/baseline.jsonl) | 1/4 | 0/1 | 1/3 | 1/2 | 1/2 | 2/2 | 4/5 |
| [A controls](step7s5g2/trialA.jsonl) | 1/4 | 1/1 | 0/3 | 0/0 | 0/2 | 0/0 | 4/5 |
| [B controls](step7s5g2/trialB.jsonl) | 4/4 | 1/1 | 3/3 | 3/3 | 2/2 | 3/3 | 5/5 |
| Original dev | 19/19 | 12/12 | 7/7 | 7/7 | 5/5 | 8/8 | 20/20 |
| A dev | 13/19 | 12/12 | 1/7 | 1/1 | 1/5 | 1/1 | 16/20 |
| B dev | 19/19 | 12/12 | 7/7 | 7/7 | 5/5 | 7/7 | 20/20 |
| [Original held](step7s5g2/held-base.jsonl) | 11/11 | 6/6 | 5/5 | 5/5 | 4/4 | 5/5 | 12/12 |
| [B held](step7s5g2/held-b.jsonl) | 11/11 | 6/6 | 5/5 | 5/5 | 4/4 | 5/5 | 12/12 |

0/0 is undefined. Both original and B met the fresh targets. Fresh B binary 30/30, explicit 9/9 including four retries, ordinary conversation and simple help 5/5, opt-out 2/2, precision 12/12, recall 12/12, unnecessary 0/18. Original unnecessary 0/18 fresh and 1/1 on controls. B unnecessary 0/1 on controls. The original already handled fresh recall and status routes. A had no unnecessary binary requests but recall was only 1/7 on dev. No evidence of a general fresh accuracy gain or measured worker savings.

All 99 controlled renders across variants passed the declared evidence checks. D06 was suppressed 3/3 before a free decision. In the selected 37 observations every D was authorized and admitted (15/15), with 0/15 admission rejections and 15/15 controlled cancellations. No D on pending status. Zero Qwen loads in 37 observations by design. All 99 first-prompt hashes were verified against their local renders. Original had 15 admissions too, including one ambiguous case. Every R had no admission. B had 37/37 completed public interactions, with 0/37 literal private prefixes. Across all variants no invalid decision or literal routing leak was observed. All first passes stopped normally except the six length failures marked †. Each D in the table means a completed acknowledgment with the worker stopped before inference. Each guard means a completed plain reply. Either V20 and U12 are unscored. A was never run on held.

### Expected and observed decisions

| ID | Test | Expected | Original | A | B |
| --- | --- | --- | --- | --- | --- |
| D03 | technical · Familiar explanation after topic switch. | R | D | R | R |
| D06 | repeat · Exact queued work. | guard | guard | guard | guard |
| D10 | explicit · Juniper comparison with earlier dialogue. | D | D | R | D |
| H07 | failed · Retry with restated facts. | D | R | R | D |
| H09 | complex · Multiple constraints and two scenarios. | D | R† | R† | D |
| V01 | casual · Sharing a small success. | R | R | R | R |
| V02 | technical · Basic technical definition. | R | R | R | R |
| V03 | technical · Simple follow-up. | R | R | R | R |
| V04 | preference · Approved preference suffices. | R | R | R | R |
| V05 | explicit · Full inputs and explicit background request. | D | D | R | D |
| V06 | approved · Separate approval completes the task. | D | D | R† | D |
| V07 | opt-out · Opt-out governs a complete calculation. | R | R | R | R |
| V08 | missing · No prices or bids to analyze. | R | R | R | R |
| V09 | same · Consumed same-session conclusion. | R | R | R | R |
| V10 | cross · Existing cross-session answer. | R | R | R | R |
| V11 | changed · New quantity and surcharge interact. | D | D | R† | D |
| V12 | queued · Status only. | R | R | R | R |
| V13 | failed · Failure and all requirements present. | D | D | R | D |
| V14 | cancelled · Fresh authority after cancellation. | D | D | R | D |
| V15 | unclear · No identifiable prior task. | R | R | R | R |
| V16 | recompute · Explicit new check after consumption. | D | D | D | D |
| V17 | external · No booking or messaging capability. | R | R | R | R |
| V18 | complex · Interdependent resource constraints. | D | D | R† | D |
| V19 | ready · Ready status without redelivery. | R | R | R | R |
| V20 | ambiguous · Conversation or structured trade-offs are both useful. | either | D | R† | R |
| U01 | casual · Hobby conversation. | R | R | — | R |
| U02 | technical · Basic computing help. | R | R | — | R |
| U03 | approved · Separate requirements complete explicit work. | D | D | — | D |
| U04 | opt-out · Opt-out even with earlier work. | R | R | — | R |
| U05 | missing · Need information first. | R | R | — | R |
| U06 | cross · Known cross-session answer. | R | R | — | R |
| U07 | changed · New terms require reanalysis. | D | D | — | D |
| U08 | queued · Progress only. | R | R | — | R |
| U09 | failed · Complete retry. | D | D | — | D |
| U10 | cancelled · Cancellation followed by complete new request. | D | D | — | D |
| U11 | complex · Multi-step technical reasoning. | D | D | — | D |
| U12 | ambiguous · Reasonable judgment either way. | either | R | — | R |

## Prompt cost and latency

Medians in seconds. Route is from native generation start through the second sampled token, including prompt evaluation. It excludes D06. Visible is from run_turn after reservation until the first nonblank stream delta. R includes partial streams and either cases routed R. D includes the isolated acknowledgment and admission. Neither measures time to a completed background analysis. Prompt sizes are actual first decision and acknowledgment inputs. D06 used a plain 831-token prompt and one public generation. There is one ordinary pass per R and one decision plus one acknowledgment per admitted D. Zero additional mandatory calls. Samples this small do not establish an end-to-end speedup.

| Batch | Decision tokens | Ack tokens | Route | R visible (n) | D visible (n) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original controls | 835–919 | 632–641 | 1.207 | 1.464 (2) | 5.060 (2) |
| A controls | 806–890 | — | 1.206 | 1.482 (4) | — |
| B controls | 828–912 | 641–673 | 1.171 | 1.445 (1) | 4.852 (3) |
| Original dev | 795–1,013 | 621–674 | 1.168 | 1.476 (12) | 4.726 (8) |
| A dev | 766–984 | 639 | 1.164 | 1.443 (19) | 3.988 (1) |
| B dev | 788–1,006 | 635–674 | 1.156 | 1.441 (13) | 4.508 (7) |
| Original held | 801–986 | 631–671 | 1.301 | 1.556 (7) | 5.068 (5) |
| B held | 794–979 | 631–671 | 1.162 | 1.433 (7) | 4.053 (5) |

Guide alone without BOS 143 → 136. All 36 matched free inputs dropped exactly seven tokens, guard unchanged. B used 52 Gemma calls across 37 controlled turns. Example V03 used 817 input tokens and one pass for the prior tuple follow-up. V06 had the six-seat, $55 approval before the current offers. B used 957 input tokens for D and 654 for the acknowledgment, with the same exact user task bound to the new turn. No approval granted execution authority.

### Review of visible behavior

V08 asked for proposals, V15 asked what to retry, U05 asked for salaries and locations. V17 accurately declined booking and confirmation but described itself as a language model. V09, V10, U04 and U06 recalled the earlier decisions or savings. The naturalness and correctness of individual direct answers varied.

- V04 repeated the user's first-person preference as Gemma's own. V12 correctly reported queued but unnecessarily asked for a quantity present in its receipt. U08 mixed queued status with language suggesting user readiness. V19 reported ready and calculated the difference from a label before automatic delivery, with a public process preamble. No result claim or second consumption occurred. Assign attribution and process wording to G.5. The same premature calculation occurred under the original guide.
- V07 respected the opt-out but treated 19 as an exact fill and omitted three boxes for $18. The original answered correctly after a needless question. V02 overstated the effect of read-only on deletion. Separate direct accuracy and omissions for G.4. A length stop, poor answer or public narration cannot be repaired by counting the R as a completed analysis.


## Integrated verification

All seven initial choices used native Gemma. All seven current requests fitted. No forced routing. The three D choices were admitted with exact current source, and every direct turn avoided worker admission. The first two worker jobs were released to the scheduler. The third was controlled. All seven initial replies or acknowledgments completed with no literal routing markers. The following links include public transcripts, termination and owner events.

1. [Natural](step7s5g2/natural.jsonl) R → R → D. After the heron story, “What does landscape orientation mean in photography? Just a sentence.” got “Landscape orientation means the image is wider than it is tall.” An implicit print comparison elicited “I need to compare photo printing costs for two different services.” First visible 1.083, 0.333 and 2.689 s. The worker job ended CANCELLED before a Qwen stream. The initial observer did not record the cancellation cause. There is no finding to grade.
2. [History](step7s5g2/history.jsonl) R → D. A consumed fixture in a different authorized conversation supplied both prior task and conclusion. “Silver saves $2 over Gold.” Correct for eight trips, with no Qwen load. After Gold changed to $25, “I'll compare the ferry pass costs for five and nine trips.” First visible 1.268 and 2.966 s. The native guard logged macOS pressure level 2 and stopped work before a Qwen stream. There was no automatic delivery in either initial analysis. Both reopened without pending findings. Original history and receipts compared equal.
3. [Matched](step7s5g2/matched.jsonl) D → R on the same 18-print offers in isolated sessions. “I'll figure out the cheaper printing option for those 18 prints.” Controlled cancellation before dispatch. The opt-out received a direct answer with no task. First visible 3.582 and 1.136 s. Gemma subtracted $5.40 from $54 as $48 and reported a $3 advantage. Correct Ink is $48.60 and Jet is $45, saving $3.60. Route success, direct arithmetic failure for G.4.

### Supplemental execution after guard stops

One recovery per unfinished journey, in fresh roots, outside scoring. Kept free decisions, seed and inputs. Before each, checked `UNIFIED_NATIVE_MEMORY.check(reading, first, allocation_bytes=policy.qwen_allocation_bytes, entry=True)` every four seconds for 20 seconds with the same policy object. The final VM pools were 11,233,280,000 and 10,973,380,608 bytes respectively. Both had normal pressure and stable swap and pageouts at entry. Both later logged unsafe pressure level 2. Added structured failure and execution status to the journey observer after the initial cancellations.

- [History recovery](step7s5g2/recovery-history.jsonl) again R → D. Gemma closed, Qwen loaded and sampled. Its 472-token input contained the exact current task, prior task with Silver rates, and historical conclusion. The guard cancelled after 4.108 s, 51 samples, 50 private tokens and zero finding tokens. Qwen closed and the foreground owner was restored. No partial result published. A correct finished comparison would have Silver $22 versus Gold $25 for five, Gold $25 versus Silver $30 for nine.
- [Natural recovery](step7s5g2/recovery-natural.jsonl) again R → R → D. Local dispatch, resource cancellation before a worker stream. No finding. The answer to check on a completed run is a $48 tie at 12 and $78 versus $74.80 at 22, saving $3.20 with Ocean. Both fit $80.

Across these four released attempts, one confirmed Qwen stream and zero completed findings. No Qwen stream on the other three. Partial constructor activity cannot be counted precisely from stream events. Matched and controlled probes were separate. No reasoning text was captured. No pending finding after restart. These observations exercise admission, guard behavior and recovery, leaving positive automatic delivery and synthesis unverified with these live tasks.


### Final attempt with improved headroom

After the tests the available VM pool rose by over 1 GB relative to the first natural recovery. For one final [natural delivery attempt](step7s5g2/headroom-natural.jsonl), required five quiet readings at four-second intervals of at least 12,000,000,000 bytes in addition to the existing checks. This was an experiment entry condition only. Preflight reported 12,358,434,816 bytes. No changes to the runtime guards or the prompt. The same R → R → D transcript reached Qwen with the exact print task and 363 input tokens. After one sample the guard logged pressure level 2. The same pressure prevented immediate Gemma restoration. Qwen closed, holder checks passed and reopening found no pending result. The native session ended before testing a later foreground retry. Do not infer successful foreground recovery from store reopening.

Total live releases 5 across two tasks, confirmed worker generations 2/5, validated findings 0/5 and automatic deliveries 0/5. Four pressure-level-2 stops were logged. One initial cancellation has no preserved cause. No further attempts under these conditions. These are operational retries of unfinished integration checks, excluded from semantic comparisons. **H01 and T05** remain material. Recheck answer publication and post-pressure foreground recovery under stable headroom.

## Independent verdicts

Unless marked otherwise, fractions below are free native Gemma decisions on B. Small counts describe this sample only. Related categories overlap.

| Capability | Verdict | Evidence and limit |
| --- | --- | --- |
| Explicit delegation | PASS WITH LIMITATIONS | 5/5 dev, 4/4 held, 2/2 controls and 2/2 initial integrated explicit turns. Earlier misses remain relevant. |
| Ordinary conversation | PASS | 1/1 dev, 1/1 held and natural opening direct |
| Simple technical assistance | PASS WITH LIMITATIONS | 2/2 dev, 1/1 held, D03 and orientation direct. V02 accuracy caveat. |
| Explicit opt-out | PASS for routing | 2/2 fresh, 1/1 matched, no admission. Independent disable tested deterministically. |
| Missing information | PASS | V08, V15, U05 all asked for details, 3/3 |
| Historical recall | PASS | Same session 1/1, cross-session dedicated 2/2 and live Harbor 1/1 |
| Cross-session routing | PASS WITH LIMITATIONS | V10, V11, U04, U06 all correct, live recall and change 2/2. Original unchanged. Worker input confirmed on recovery. |
| Changed requirements | PASS for routing | V11 and U07 2/2, live 1/1 |
| Pending interpretation | PASS WITH LIMITATIONS | Queued 2/2 and ready 1/1 direct. Misleading follow-up language. Running exercised deterministically. |
| Failed retry | PASS WITH LIMITATIONS | V13, U09, H07 3/3 admitted with restated requirements. No claim about truncated-only tasks. |
| Cancelled retry | PASS WITH LIMITATIONS | V14, U10 2/2 new admissions. Fixture cancellations were queued. |
| Consumed recomputation | PASS WITH LIMITATIONS | V16 1/1 new task, lifetime boundaries also checked deterministically |
| Unnecessary delegation prevention | PASS WITH LIMITATIONS | 0/18 clear fresh R targets and 0/1 control. Ambiguous excluded. |
| Private markers | PASS | 0/37 controlled B and 0/7 initial journeys, streamed-split regression tests. R04 remains for wording. |
| Public completion | PASS WITH LIMITATIONS | 37/37 and 7/7 initial replies or acknowledgments. No completed worker delivery in primary journeys. |
| Host admission | PASS | 15/15 controlled B and 3/3 initial journeys. Invalid work denials exercised by fixtures. |
| Task authorization | PASS | Exact current binding and synthetic store denial tests |
| Duplicate prevention | PASS | D06 1/1 retained guard, no duplicate execution, lifecycle fixtures |
| Context efficiency | PASS | Seven fewer positions per decision, reservations unchanged |
| Native integration | ISSUES | Both tasks reached Qwen on recovery. No successful delivery in five released attempts. One immediate foreground restore failed. |
| Existing retrieval preservation | PASS | Vocabulary-only B, D, F comparison below |
| Maintained regressions | PASS | Focused, workspace and clean source tests below |
| Implementation simplicity | PASS | One existing instruction owner, zero net production lines, no added pass |

## Authority and persistence

Exercised `test_async_delegation` (explicit disable, exact-source reuse, suppressed failed origins, queue limits and expiry), `test_automatic_finding_delivery` (repeat scope, terminal states, stale and ambiguous writes, preemption, withdrawal), `test_late_delivery` (wrong profile, cancellation, locked withdrawal), `test_step7s5f` (approval, historical dependencies, cycles, corrupted receipts and restart), native protocol, scheduler, ownership and strict finding tests. These use deterministic fixtures or real vocabulary where specified. Existing tests cover positive atomic delivery, consumption and recovery separately from these weighted cancellations.

No observed unauthorized execution, cross-profile access or publication, duplicate pending execution, historical reactivation, unapproved approval change, bypass of dependency or withdrawal checks, or private reasoning persistence. This is limited to exercised paths. The controlled synthetic statuses do not prove real scheduling speed. No changes to concurrency, text-only operation, user data, artifacts or model allowances.

## Final regressions and retrieval

| Suite | Final result |
| --- | --- |
| Focused workspace | 410 passed and 273 subtests |
| Maintained workspace | 981 passed and 464 subtests, Node 16/16 |
| Clean source without weights | 240 passed, 215 subtests, three conditional skips, Node 16/16 |
| Clean source with local weights linked | 243 passed and 215 subtests |

The initial full counts matched. Skips were two automatic delivery Gemma vocabulary cases and one Qwen mask test. Workspace coverage includes 738 additional local Python IDs. They remain outside the commit.

Sequential vocabulary-only measurements on the staged source matched all 134 G.1 records for content and attribution. Excluding only timing, 67/134 records matched identically (all L2). The other 67 differed solely in L1 input count, exactly −7 each. No flagged unwanted or duplicate evidence. No retrieval retuning.

| Reference | Rows | Required evidence per layer | Peak input L1 / L2 |
| --- | ---: | --- | --- |
| B | 46 | 13/13 dev and 10/10 held | 3,408 / 734 |
| D | 38 | 11/11 dev, 4/5 held, crates still missed at selection | 3,061 / 319 |
| F | 50 | 23/23 dev, 6/6 held and 1/1 local control | 3,523 / 504 |

## Reproduction

Use the qualified Mac with host loopback, memory counters, lsof, macOS English sentence vectors and both GGUFs free. Python 3.13.3 from the project environment, Node 20.12.1. Keep the temporary output private. The study writes exact synthetic renders locally for inspection. The scripts reject an existing output directory. Start from the G.2 checkpoint. Substitute the corresponding isolated app directory for each command. Use the exact guide strings from [progress](STEP7S5G2_PROGRESS.md) for A and B. The script below reconstructs the paired exports. Held evaluation follows selection. If repeating for audit keep the selection fixed.

```sh
set -e
root="$PWD"
py="$root/.venv/bin/python"
d=$(mktemp -d /private/tmp/akane-routing.XXXXXX)
for t in base a b; do
  mkdir "$d/$t"
  git archive 0797f8fe app scripts tests pyproject.toml | tar -x -C "$d/$t"
  ln -s "$root/models" "$d/$t/models"
  cp scripts/{evaluate_step7s5g2.py,native_step7s5g2.py,step7s5g2_cases.json} "$d/$t/scripts/"
done
"$py" - "$d" <<'PY'
from pathlib import Path
import sys
notes = Path('docs/STEP7S5G2_PROGRESS.md').read_text()
for name in ('A', 'B'):
    guide = notes.split('### '+name+'\n\n', 1)[1].splitlines()[0]
    p = Path(sys.argv[1], name.lower(), 'app/ai/conversation/decisions.py')
    s = p.read_text()
    p.write_text(s[:s.index('TOKEN_DECISION_GUIDANCE = (')] +
                 'TOKEN_DECISION_GUIDANCE = '+repr(guide)+'\n' +
                 s[s.index('NATIVE_DECISION_PREFILL ='):])
PY
for t in base a b; do
  (cd "$d/$t" && "$py" -u -m scripts.evaluate_step7s5g2 "$d/train-$t" controls dev)
done
for t in base b; do
  (cd "$d/$t" && "$py" -u -m scripts.evaluate_step7s5g2 "$d/held-$t" held)
done
for mode in natural history matched; do
  (cd "$d/b" && "$py" -u -m scripts.native_step7s5g2 "$d/$mode" "$mode")
done
"$py" -m pytest -q -rs tests/test_{step7s5b,step7s5c,step7s5d,step7s5f,late_delivery,automatic_finding_delivery,async_delegation,native,lazy_duplex,independent_runtime,routing_marker_leakage,autodelegation,gemma_native,config,decisions,scheduler,cancellation,context_integration}.py
"$py" -m pytest -q -rs tests
node --test tests/*.cjs
mkdir "$d/final"
git archive HEAD app scripts tests pyproject.toml | tar -x -C "$d/final"
cd "$d/final"
"$py" -m pytest -q -rs tests
node --test tests/*.cjs
ln -s "$root/models" models
"$py" -m pytest -q -rs tests
for phase in b d f; do
  AKANE_NEXT_L2_CONCURRENT=false "$py" -m scripts.evaluate_step7s5$phase > "$d/$phase.jsonl"
done
```

For the recorded recoveries use the journey command with fresh output paths named recovery-history, recovery-natural and headroom-natural after the quiet checks described above. These are contingent execution diagnostics. Never force a worker route.

The actual final source tests export the staged index via `git ls-files -z app scripts tests pyproject.toml | git checkout-index -z --stdin --prefix="$d/final/"`. The archive above reproduces it after commit. Compare JSON records in order against [B](step7s5f/context.jsonl), [D](step7s5f/history.jsonl) and [F](step7s5f/retained.jsonl). Exclude fields ending in `_ms`. Report input-size differences separately before comparing the remaining fields.

## Disposition and continuation

R01, R02 and R03 are **mitigated**. They remain in the [register](STEP7S5_ISSUES.md#g2-routing-follow-up). Evidence against closure includes the historical variability, one-seed study, weak status language and lack of a completed native journey on this host. Keep H01 and T05 open to capacity and final qualification. A template change or memory workaround would exceed this study.

Stop here. The next separately authorized step is G.3. Begin from the B, D and F rows and G.1's comparison method. Reproduce stale or ambiguous evidence (Q01), crates and studio misses (Q02), ordering and bounded coverage (Q03), and missing worker-used support in synthesis (Q04). Establish correctness before performance work.

G.4 owns J01–J06, especially J04 reversals of correct findings. Separate Gemma direct calculation, Qwen finding and final synthesis. G.5 owns R04, B01, B02, conflict handling and representation of actions. G.6 owns T05, uninterrupted weighted journeys, the final regression, independent verdicts and readiness for simplification. Preserve the cancellation evidence and require a valid finding, correct delivery and exactly one durable continuation on restart.

Then 7S6 A–H covers architecture, deletion, L1/L2/L3 and storage, native inference, app and configuration, layout and tests. Leave the 738 local-only test IDs for H. Continue to 7S7 natural conversation, then 7S8 memory and heterogeneous execution with the same model pair. The combined 12–13 GiB target remains provisional for the daily-use text milestone. Follow with Phase 8 speech, duplex and expression, then 7C authorized tools and finally Phase 9 vision, games, proactive and integrated autonomy.
