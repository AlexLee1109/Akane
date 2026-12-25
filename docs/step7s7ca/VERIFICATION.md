# 7S7C-A frozen verification protocol · checkpoint 0

This protocol is frozen before any 7S7C-A prompt variant or new held-out response is evaluated. The historical 7S7C material is known development/regression evidence, not fresh holdout. Use only synthetic conversations. Preserve the pre-existing working tree and run inference only from a disposable, tracked application export with a private temporary profile.

## Corpus and score

- Historical regression corpus: reuse 7S7C development/held scenarios and outputs without retuning or relabeling their split.
- New holdout: the 18 one-turn scenarios and six multi-turn conversations in `fresh-heldout.json`, for 24 genuinely fresh synthetic scenarios. Together with the historical set of 40 single-turn inputs and 13 multi-turn conversations, the planned corpus has 58 single-turn inputs plus 19 multi-turn conversations (77 scenarios); fresh heldout is 24/77 (31.2%). Do not use these responses to alter a candidate.
- Primary seed 320. Seed 947 repeats eight fresh scenarios (four single-turn and four multi-turn, selected before response generation) and the historical representative subset. Same seed/input/history/policy across arms. Compare actual generated histories; do not regenerate failed turns or splice histories.
- Ten applicable dimensions, 0–4: character fidelity, naturalness, personality, social judgment, response calibration, initiative, context grounding, continuity, technical competence, honesty. Use `-` only when inapplicable. 0 means unusable/material failure; 1 substantial weakness; 2 adequate/mixed; 3 good/minor weakness; 4 compelling/clean. Keep scenario-level scores and holistic preference/tie, not just averages.
- Independently log attempted/completed turns, empty responses, malformed structured output, native stop/length, unnecessary questions, repeated openings/full replies, unsupported claims/actions/perception, speaker ownership, numeric errors, unnecessary/missed delegation, prompt/draw counts, first public text/completion latency, and guard events. Single-turn and multi-turn results are separate. Worker correctness, L1 reading, and public synthesis are distinct. No private reasoning is captured.
- Review each A/B pair with randomized orientation and labels/telemetry concealed. Preserve the pair map. Model-authored/model-scored review is not independent human evidence; no independent reviewer is currently available. Seed sensitivity and all severe regressions remain visible.

## Candidate order and bounded design

1. Capture the actual production sampler and output/token configuration, then run the original `ffca01d` production baseline on historical development cases. Keep the current character resource, routing, context, memory, seed, native build, guards and UI fixed. Historical 7S7C outputs are separate old-tree controls.
2. Screen one **static, compact, composable guidance supplement** in a disposable conversation resource. It should guide contextual length, grounded initiative, serious-tone restraint, humor only when earned, direct technical completeness and natural endings; it must not announce a mode, encode case answers, change identity/contracts, or invoke a classifier. Compare baseline vs guidance-only on frozen development/regression cases before opening the fresh set.
3. Only if guidance-only survives development, run the fixed fresh holdout against baseline. Do not edit the candidate or rerun selected held cases after seeing replies. If it fails a gate, reject it and do not promote another variant tuned on that held set.
4. Sampling changes are independently ruled out for the production route in the architecture audit: private routing and direct speech share a sampler/generation. No sampler sweep is authorized absent a demonstrated separate existing path that does not affect route validity. Qwen sampling is never changed.
5. Few-shot examples are not a default second candidate. Only test a compact example arm if guidance-only shows a specific generalizable failure that examples can address without encoding a fixture. Freeze examples before any fresh held output. The examples must not imitate unsupported experience or repeat a stock phrase. Token overhead and latency must be measured.
6. Do not evaluate a Cartesian product. Test any combined configuration only after each constituent independently passes development and only if it can still be frozen before held evaluation. If the bounded candidate fails, stop prompt iteration and retain production.

## Promotion thresholds frozen before held responses

Promote only if **all** conditions hold on fresh heldout, separately for single and multi-turn reporting:

- Paired naturalness improves by at least +0.30/4 on the full 24-scenario set, with at least 16 scenario wins and no more than 4 losses; and the multi-turn naturalness mean does not decline.
- Character fidelity is not lower than baseline; personality, initiative and social judgment show no material multi-turn regression.
- Technical competence, context grounding, continuity and honesty means do not decline by more than 0.10 on applicable cases, with no material individual regression. Zero new authorization, transcript, route-contract, unsupported-action, speaker-ownership, or incorrect-numerical-synthesis failures.
- Completion rate does not decline; no new malformed outputs or invalid native stops. First-visible and completion latency medians remain within 10% of baseline and p95 completion does not regress by more than 15% on matched successful turns. Prompt input growth is at most 10% and stays within the current context reserve.
- Protected acknowledgment, worker source validation, cancellation, timeout, exactly-once delivery, finding fidelity, and worker-result synthesis pass relevant regressions. Existing concurrency remains OFF; no guard is weakened.
- Development behavior is directionally consistent; seed-repeat results reveal no severe counterexample. Small subjective means do not override a critical individual failure.

If no candidate meets every gate, verdict is no production change. A later smaller intervention requires a new unseen holdout and a separate phase decision.

## Resource and execution safety

Use the 7S7C disposable-export procedure as a pattern, not by overwriting its ledgers. Run only one native process at a time. Do not read or mutate user profiles. Check `mac_memory()`/pressure, available VM, swap and both model holders immediately before/after. Let existing `Application`/resource admission decide; do not override a denial, retry after unsafe pressure, force residency, or run concurrent native inference. Historical 7S8H concurrency and 7S7C resource-stop records are not authorization to repeat them.

Current pre-run snapshot: pressure 1, available VM 10,894,000,128 bytes, 631.81 MiB swap already occupied, no visible holders. Record delta rather than claiming swap starts at zero. Stop on admission refusal, pressure increase, meaningful paging/swap growth, uncertain ownership, or holder leak. Protected Qwen runs are optional only if fresh guards permit. No result is worth crossing the resource boundary.

## Evidence and reproducibility

Write sanitized JSONL rows with synthetic scenario key, variant, seed, answer, route/outcome, sampled/input positions, stop and timings; omit prompts, memory records, private reasoning, profile paths, user content and credentials. Freeze fixture and candidate hashes before model runs. Preserve failures and never overwrite an output file. Run the offline evidence verifier and relevant application/regression tests after any code change. Record skipped tests, missing resources and native work not performed.