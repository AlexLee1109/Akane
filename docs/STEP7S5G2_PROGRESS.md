# 7S5G.2 · Routing qualification progress

## Audit · December 13, 2026

Base main 0797f8feacd59f4b3ac2af6e1c9e573f5bff53ef, nine ahead, empty staged diff, 6,331 untracked paths. git status --porcelain --untracked-files=all, git diff --stat, git diff --cached --stat. Nine existing adapter, server, native and UI edits identical to G.1 (git diff | shasum 4907fd4ffbc23dd28b67e5873d20ac0bbfe3c512). Use committed app export for native runs. No edits to those files.

Reviewed G.1 handoff, progress and register, A.1 cases and evaluator, B, B.1 and conversations, C, D, E and F evidence. Use A.1 24/27 including repeat prevention, 23/26 free choices. H09 is implicit in its versioned wording. A draft has missing metrics. R01 covers explicit misses, R02 state and retries, R03 unnecessary work. No retuning of retrieval or analysis.

Spoken decisions use interaction.py, decisions.py and gemma.py for identity, policy, sidecars and cue. Native R + newline opens public speech on the same sampler. D + stop requests current u0 only. Host suppresses exact pending repeats before routing, exposes four receipts with 96-character labels, suppresses undelivered origins and binds current revision, profile, incarnation and support. Reserved jobs and invalidations are hidden. Cancellation and queue expiry are distinct. Ready results await automatic delivery. Consumed evidence can inform a fresh request. Scheduler and detached checks at borrow, publication, claim and both write locks stay in place. No new semantic host branch or extra generation. Next freeze a compact matched study and inspect actual renders.

## Frozen evaluation

Baseline just rerun with .venv/bin/python -m pytest -q -rs tests and node --test tests/*.cjs. Workspace 981 + 464 subtests, 16 frontend. git archive HEAD app scripts tests pyproject.toml with same absolute interpreter 240 + 215 and three vocabulary skips, linked local models directory 243 + 215. No failures. Host loopback and memory counters required.

scripts/step7s5g2_cases.json SHA-256 024ad5713074abc9a6ed0fe08d21925943a238364048da32c2dbdc7f78424866. Controls D03, D06 (guard), D10, H07, H09 use A.1 requests and setup. 20 fresh dev including one either, 12 held including one either. One primary seed 320. No diagnostic repeats planned. Compare development and controls first. Prefer higher development accuracy without dropping opt-outs, ordinary assistance, public completion or control reliability. Treat small tradeoffs cautiously. Evaluate held only after selection, paired against original only if changed. No held retune. Stage A missing evidence is outside semantic scores. D means admit new work and cancel before load in controlled batches. R means public speech without admission. Guard means no free decision. Review direct clarification and promises separately.

Integrated tasks fixed before scoring. Natural hobby and simple explanation then an unforced multi-constraint comparison. Historical synthetic Harbor calculation, direct recall across sessions then changed prices. Matched new analytical request with explicit background versus opt-out. Execute admitted work in journeys one and two. Pause the matched pair before worker dispatch. Next run native baseline using synthetic-only profiles in the isolated G.1 app.

## Native baseline

`.venv/bin/python -u -m scripts.evaluate_step7s5g2 /absolute/fresh/baseline controls dev` in the clean app export with the manifest and G.2 driver copied to scripts. Saved docs/step7s5g2/baseline.jsonl. 25/25 inputs fitted. Controls 1/4 plus guard D06. D03 overdelegated, H07 failed receipt and full new retry present but direct, H09 direct exhausted 256. Dev 19/19, V20 either D. 24/25 completed replies or acknowledgments. All ten requests admitted then cancelled, no worker loads. V19 ready status included fresh arithmetic from its label. Next test a concise precedence rule in a separate export. No production changes yet.

## Comparison in progress

A gives precedence to direct exceptions, then requests for deeper work. Rejected. 114 guide tokens, controls 1/4, development 13/19 with 1/7 recall and just 16/20 public completions. New narration and direct errors on Juniper and the opt-out. See docs/step7s5g2/trialA.jsonl. Next use the last comparison budget for B, prioritizing D for explicit work and describing failed or cancelled attempts as over. Same controls and development fixtures. Saved wording for reproducing each variant below, with spaces between sentences and no trailing whitespace.

### A

Decide privately before solving. Only the current user can request new work. R means reply now. D means reason more deeply in the background. Choose R for an opt-out, missing essentials or equivalent work pending or ready. Clarify or report status as needed. Otherwise honor requests for deeper work with D, including fresh checks and retries after failure or cancellation, however easy. Use D for new analysis with interacting constraints or dependent steps. Use R for conversation, corrections, recall, simple calculations and familiar technical explanations. After R and the newline, speak directly.

### B

Choose before solving. Only the current user message can request new work. D means use your own deeper reasoning in the background. Choose D for explicit requests to do so, even for easy tasks. Failed or cancelled work is over. Choose D for a requested retry. Choose D also for new analysis requiring multiple dependent steps, interacting constraints or investigation. R means reply now. Use R for conversation, recall, corrections, familiar technical explanations and simple calculations. Always respect an opt-out with R. Use R to report ongoing or ready work without repeating it, or ask for essential information missing from the available context. After R and the newline, speak directly. Keep the decision private.


## Comparison complete

B scored 4/4 free controls and 19/19 development with D06 plain, 25/25 public completions and 10/10 D admitted. No loads. V20 either R. Saved docs/step7s5g2/trialB.jsonl. V04 speaker reversal, V07 incomplete answer, V12 needless confirmation and V19 premature calculation remain separate public-quality concerns. B restored all three historical misses without a fresh binary tradeoff. Same depth request and status rules, different emphasis. Do not infer general reliability.

## Retained before held

Only app/ai/conversation/decisions.py TOKEN_DECISION_GUIDANCE, 143 → 136 tokens. Verified byte-equivalent B after line wrapping by SHA-256 4036ebea45b02519bd757e68e345d59fd073cfedcc9e6c6ff7bb6fa80494d93f. No changes to other instructions, parser, settings or authority. Next run paired held on original and B once each via `.venv/bin/python -u -m scripts.evaluate_step7s5g2 /absolute/fresh/held held`. No further tuning.

## Held evaluation complete

Both guides 11/11 binary with 6/6 R, 5/5 D, 4/4 explicit, 12/12 public, U12 either R. No exclusions, loads or duplicate requests. U08 queued language remains imprecise. Saved docs/step7s5g2/held-{base,b}.jsonl. Next run `.venv/bin/python -u -m scripts.native_step7s5g2 /absolute/fresh/MODE MODE` sequentially for natural, history, matched in the selected B export. Observe actual automatic execution and restart state. No controlled fallback.

## Integrated native primary observations

Saved natural, history, matched JSONL in docs/step7s5g2. 7/7 free Gemma decisions. First two D turns admitted then cancelled before a Qwen stream, zero deliveries. Natural cause not retained, history guard reported pressure level 2. Both restored Gemma, no recoverable result after restart. History recall had original rates and conclusion. Matched D acknowledged then controlled cancellation. Matched R respected the opt-out but gave $3 instead of $3.60. No production workaround. Added failure and execution fields for any future missing worker result. Next try one supplemental integration run per unexecuted job after a quiet 20-second admission check. Keep primary results, same guides, guards and seeds. No rerouting for a higher score.

## Supplemental native verification

Saved recovery-history and recovery-natural JSONL. After 20 seconds of checks per job, Qwen actually began on history. Exact task, prior task and conclusion fitted in 472 tokens. Pressure 2 stopped it after 51 samples, zero finding tokens. Natural stopped under the resource guard before Qwen generation. No result, durable consumption or automatic synthesis in these observations. Zero new pending results on restart. No bypass, no scoring these as additional semantic cases. Next verify focused, maintained, staged clean export and B/D/F retrieval. Consider further execution only with materially improved headroom.

## Final regression testing

Focused 410 + 273 subtests. Maintained workspace 981 + 464, Node 16/16. Staged clean export 240 + 215 with three vocabulary skips, linked 243 + 215, Node 16/16. All passed. All 99 controlled hashes verified. B/D/F vocabulary-only with process-only sequential setting matched the 134 G.1 reference records except timing and exactly seven fewer tokens on all 67 L1 rows. L2 unchanged. Q02 crates remains. Reproduction commands in the [handoff](STEP7S5G2_ROUTING_QUALIFICATION_HANDOFF.md#reproduction).

After regression, pool samples 12.03–12.46 GB compared with natural recovery's 10.67 GB. Next check whether the additional headroom holds for 20 s. Only if sustained, attempt natural delivery once under improved conditions with unchanged policy. No change to primary metrics. Then validate staged scope, create the phase checkpoint and stop.

## Final native outcome and scope

Saved docs/step7s5g2/headroom-natural.jsonl. The stronger quiet check held. Preflight 12,358,434,816 VM bytes. Qwen sampled the exact photo task once. Pressure 2 stopped it and prevented immediate Gemma restoration. Qwen closed, holder checks passed, store reopened with zero pending findings. Subsequent foreground retry not tested. Five releases, two confirmed worker streams, no finding or delivery. ISSUES. No further native experiments. H01 and T05 retained. Only the guide, three evaluation files, synthetic evidence, register, progress and handoff belong to the checkpoint. Stop after G.2.
