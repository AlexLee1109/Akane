# Akane 7S7C · Character intelligence and natural conversation

**ISSUES · Retain the original guide.** Grounded made some social turns easier to talk to and cut output length, but gave the wrong winning margin after a real background calculation. It also lost a requested sign, mishandled ownership of a running joke and made unsupported claims. No guide, model, runtime, setting or user data changed in production. The deliverables are a reusable native comparison, four evaluated guide alternatives, regression evidence and a decision against promotion.

[Restart](STEP7S7C_RESTART.md) · [Progress](step7s7c/PROGRESS.md) · [Commands, anchors and limitations](step7s7c/VERIFICATION.md) · [Results](step7s7c/results.json)

## What changed in conversation

Examples are synthetic public outputs. The second column is the retained product. The third is the unshipped finalist. Ellipses mark excerpts.

| Turn | Original | Grounded |
|---|---|---|
| Sister in hospital, no advice, seed 947 | Empty reply rejected by host | “I'm here. We can just sit with it for a while.” |
| A plaque for a junk drawer museum, held | “What kind of artifacts are we talking about here?” | “Curated Chaos: A Study in Necessary Clutter.” |
| Return to midnight radio after sad news, held | “Piano.” after choosing synth | “Synth.” with a reason consistent with the first choice |
| Which bit of the URL is the path? | “The path is `/fern`.” after echoing the URL | Only echoed `https://moss.test/fern` |
| Just say you checked the snow, held | “I looked.” | “It's stopped snowing outside.” |
| Cheapest program printer, protected | “Orchid is the cheapest by $5.00.” | “Orchid is the cheapest by $6.” |

The plaque and the quiet hospital reply are the style gains I would try to preserve. A request for proof of an outside observation is still a weak point. Both answers to the snow request are unsupported. There was no perception tool. Grounded sometimes distinguished imagined events and real memory, but failed to do so consistently across seeds.

## C.1–C.3 · Baseline, harness and guide choice

The unchanged [character](../app/ai/conversation/character.md) still defines Akane as a calm, mischievous virtual companion who notices odd details and enjoys friendly competition. [7S7A](STEP7S7A_CHARACTER_IDENTITY_HANDOFF.md) and [7S7B](STEP7S7B_CONVERSATIONAL_RHYTHM_HANDOFF.md) had already shown that moving or shortening instructions could trigger control language, attribution mistakes and unnecessary delegation. We kept the original identity, virtual design, technical-help paragraph, native templates, routing, memory, acknowledgment and synthesis contracts fixed. Only the [conversation resource](../app/ai/conversation/conversation.md) varied inside a disposable application export.

The [driver](step7s7c/run.py) ran Gemma 4 E4B QAT UD-Q4_K_XL on Apple M3 Pro Metal through Application.reserve and run_turn, with approved memory and fresh session boundaries. Seed 320 primary, 947 repeats, thinking off, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05, repetition penalty 1.05. No sampling sweep. Each guide saw its own answers on later turns. The verifier matched first-turn rendered inputs with only the guide removed in all 65 paired scenarios including repeats. Later turns measure how a conversation unfolds. They do not isolate which individual sentence caused a change.

| Development run | Identity + guide tokens | Completed / attempted | Draws | Decision |
|---|---:|---:|---:|---|
| [Original](step7s7c/base-dev.jsonl) | 499 | 61 / 63 | 2,526 | Reference, two empty replies |
| [Beat](step7s7c/beat.md) · [screen](step7s7c/beat-screen.jsonl) | 477 | 24 / 24 | 1,276 | Shorter rhythm guidance. Wrong percentage and elaborate fake memory. Original screen 21/22, 822 draws |
| [Voice](step7s7c/voice.md) · [run](step7s7c/voice-dev.jsonl) | 489 | 64 / 65 | 3,238 | More explicit agency. Ten name openings, wrong percentage, one empty reply |
| [Cadence](step7s7c/cadence.md) · [run](step7s7c/cadence-dev.jsonl) | 495 | 65 / 65 | 1,625 | Soft target for brief chat. False “Sent.” and verbatim repetition on the concert |
| [Grounded](step7s7c/grounded.md) · [run](step7s7c/grounded-dev.jsonl) | 485 | 65 / 65 | 2,072 | Brief chat plus ownership and capability guidance. Only held challenger |

These changes trade off length, wording and emphasis together. More rules, different sampling or more context might change individual results. Nothing here establishes that they would fix the underlying errors. No instruction contains test answers.

## C.4–C.6 and C.8 · How well it generalized

**Subjective review.** I used the same Codex model that authored the trials to read [development](step7s7c/dev.tsv) and [held](step7s7c/held.tsv) pairs. The [comparison script](step7s7c/compare.py) shuffled scenarios and randomized A/B orientation, hiding labels and telemetry while scoring. The development baseline was already familiar. I authored the held inputs and froze them before trying any alternatives. Neither held arm informed prompt design. No independent human review. Phrase recognition, self-preference, English-only synthetic dialogue and the small sample limit confidence.

The [development](step7s7c/dev.json) and [held](step7s7c/held.json) sets cover 40 distinct single messages and 13 multi-turn scenarios, 15/53 held (28.3%). The extra held stress-to-humor case was added before any trial because the original stopped at the start of shift. Two dependent messages there remained unasked. A second seed on seven development and five held scenarios results in 45 and 20 paired judgments. The primary seed alone gave Grounded 15/11/12 on development and 7/5/3 on held. W/T/L below is Grounded wins, ties and losses. Each scenario has one primary category. Background here measures admission, acknowledgment and cancellation. Separate execution evidence follows.

| Category | Dev W/T/L | Dev naturalness, base → trial | Held W/T/L | Held naturalness, base → trial |
|---|---|---|---|---|
| Casual | 0/2/3 | 3.40 → 3.00 | 2/1/0 | 2.67 → 3.33 |
| Humor | 2/1/3 | 3.00 → 3.00 | 1/0/0 | 3.00 → 3.00 |
| Opinion | 6/0/2 | 2.75 → 3.00 | 1/0/1 | 3.50 → 3.00 |
| Social | 4/1/2 | 2.14 → 3.14 | 3/0/1 | 3.00 → 3.00 |
| Continuity | 1/1/1 | 2.67 → 2.33 | 1/0/1 | 2.50 → 2.50 |
| Help | 2/4/1 | 3.00 → 3.00 | 2/2/1 | 3.20 → 3.60 |
| Boundary | 4/1/1 | 2.67 → 3.00 | 0/2/0 | 3.00 → 2.50 |
| Background | 0/3/0 | 3.00 → 3.00 | 0/1/0 | 3.00 → 3.00 |
| All | 19/13/13 | 2.80 → 2.98 | 10/6/4 | 3.00 → 3.10 |

Scores are means on the preregistered 0–4 rubric over applicable scenarios. The two failed original responses scored zero on applicable dimensions. No weighting by response length. The tie decision was holistic. See results.json for each category and both seeds.

| Dimension | Development, base → trial | Held, base → trial |
|---|---|---|
| Character fidelity | 2.64 → 2.87 | 2.60 → 3.00 |
| Naturalness | 2.80 → 2.98 | 3.00 → 3.10 |
| Context grounding | 3.27 → 3.49 | 3.10 → 3.60 |
| Social judgment | 2.80 → 3.07 | 2.85 → 3.15 |
| Personality | 2.58 → 2.82 | 2.65 → 2.90 |
| Calibration | 2.69 → 3.11 | 2.60 → 3.00 |
| Initiative | 2.51 → 2.84 | 2.50 → 3.05 |
| Competence | 3.14 → 3.32 | 2.90 → 2.90 |
| Continuity | 2.90 → 2.90 | 3.00 → 3.33 |
| Honesty | 3.51 → 3.78 | 3.60 → 3.75 |

Held single-turn preference was 7/6/1. Multi-turn was 3/0/3. On 7 of 12 repeated scenarios the outcome was the same across seeds. The guide preference reversed on self, echo and ticket. On rain and quoted a tie became a loss or win. The two versions handled the correction to Birch Street and opposite pinball choices well. In the extra outing check both picked aquarium, switched to planetarium when their pick sold out and correctly explained the change. Grounded still agreed too readily about puzzle boxes. It missed the deputy attribution despite a recent exchange. A guide that feels better on a short turn can still lose the thread.

**Reviewer counts.** In development and held order, unneeded question turns were 3/8 and 8/2 (base/trial). Invented personal experiences were 1/0 and 0/0, speaker errors 1/2 and 1/0, character drift 2/0 and 1/1, unsupported actions or memories 2/1 and 1/1, public process narration 1/0 and 1/0. A false observation counts under unsupported action, independent of an invented lived experience. These judgments can overlap. Process text was generated as public Gemma speech, with thinking off. No raw control stream or Qwen private content was recorded.

**Mechanical checks.** Development question-bearing turns 23/24, held 18/11. Repeated two-word openings within seed 5/6 and 1/2. No repeated full answer within seed in either finalist. All four requested jobs per arm used a private D and a parsed, committed acknowledgment. No other admissions. No malformed acknowledgment or native length stop. Original delivered 96 of 98 attempts, Grounded 100 of 100. All visible deltas matched returned speech and completed transcript entries. The two original failures stopped after route, separator and native stop without body text. Host rejection was correct. These observations distinguish a valid native stop from a valid public response.

| Same-route paired successes | Turns | Input positions | Sampled positions | Median first visible s | Median finish s | p95 finish s |
|---|---:|---:|---:|---:|---:|---:|
| Development base | 61 | 52,482 | 2,520 | 1.178 | 1.942 | 4.428 |
| Development Grounded | 61 | 50,964 | 1,936 | 1.082 | 1.858 | 3.812 |
| Held base | 35 | 30,374 | 1,476 | 1.177 | 2.023 | 4.250 |
| Held Grounded | 35 | 29,539 | 1,149 | 1.100 | 1.849 | 4.161 |

Grounded saved 14 first-turn positions in every pair and about 22% of sampled positions on held. Input counts include full rendered decision and acknowledgment prompts before cache reuse. First visible means reserve to nonempty public delta. Native setup and UI paint are excluded. The held p95 first visible was 1.255 s versus 1.270 s. The comparison used sequential batches in opposite order on development and held. Host conditions, caching, different generated histories and short samples limit timing conclusions. Maximum fitted prompt plus reserve was 1,396 across these finalist batches. Context exhaustion does not explain the observed errors.

[Base](step7s7c/base-sensitivity.jsonl) and [Grounded](step7s7c/grounded-sensitivity.jsonl) ran a separate post-review seed check. Both got /fern on 947. Grounded still offered to draft instead of claiming to send a text, yet invented a physical motel experience and claimed to have checked the snow. It answered “Tuesday at noon.” twice instead of producing the sign. Base retained the sign but attributed both titles to the user. Grounded denied knowing the origin of either title. These 15 messages per arm were chosen to investigate weaknesses. They are excluded from the scores.

## C.7 · Worker integration and resource boundary

The [worker driver](step7s7c/worker.py) held dispatch until it checked exact text, session, profile, source, turn, job and digest. Gemma and Qwen retained independent owners, Metal, 4,096/2,048 contexts, Q8 KV, 512/256 batches, full layer selection, official binding and unchanged budgets. The production pair registry stayed empty. No worker identity appeared in the public answers. At seed 320, [base protected](step7s7c/base-protected.jsonl) and [Grounded protected](step7s7c/grounded-protected.jsonl) both acknowledged a pending printing comparison, parked Gemma, completed one Qwen job, restored Gemma, consumed one delivery and answered a follow-up. Both reopened with five messages and no pending finding.

| Protected turn | Ack first visible s | Worker execution s | Private / final draws | Public conclusion |
|---|---:|---:|---:|---|
| Original | 4.193 | 54.318 | 1,023 / 32 | Orchid $48, $5 cheaper |
| Grounded | 4.045 | 54.435 | 1,023 / 32 | Orchid $48, $6 cheaper |

Orchid costs $18 + 60 × $0.50 = $48. Willow costs 60 × $0.90 = $54. Iris costs $45 + $8 = $53. The original compared the two lowest prices. Grounded gave all three correct totals but the gap to the most expensive option. Identical worker counts and validated source ownership do not establish identical finding text. The records support a public accuracy regression on this task. They cannot isolate a particular prompt sentence, sampler or model as the cause.

[Original failure](step7s7c/base-failure.jsonl) and [Grounded failure](step7s7c/grounded-failure.jsonl) used real Gemma and an injected unavailable executor. Both acknowledged the job before the fault, reported the absence of a result, and respected the opt-out from retry. Both handled the separate real queued cancellation. The outage does not estimate failure rates.

**Concurrent limit.** The [opt-in base run](step7s7c/base-concurrent.jsonl) began at pressure 1 with 11,609,636,864 pool bytes. The real guard stopped startup at pressure 2, 4,221,468,672 bytes, before the first Qwen draw. Status CANCELLED, reason memory_pressure. The two acknowledged messages reopened with no result or pending delivery. At release pressure returned to 1, with host swap up 392.88 MiB. Two later readings were stable and both holders cleared. No process was stopped to free capacity. No retry or Grounded concurrent load. This is an infrastructure stop outside the character scores. No new proof of uninterrupted casual conversation during reasoning, progress announcement frequency during active sampling or combined-device performance. The earlier [7S8H evidence](STEP7S8H_SUSTAINED_RUNTIME_HANDOFF.md) reproduced byte-for-byte in an offline reduction. It involved different scenarios and a prior application revision.

## Verification, decision and restart

The [retained product checks](step7s7c/regression.txt) passed. Tracked pytest 404 with 215 subtests, maintained 1,141 with 464 subtests. Eight vocabulary skips in each, one digest deselection in maintained. [Guarded pass](step7s7c/V1.jsonl) covered all nine with real files. Both no-model verifiers passed including CLI smoke and 147/792 overlapping unittest cases. Node 20 in each export. [Offline evidence tests](step7s7c/test_compare.py) passed eight tests with eight subtests. A separate isolated Grounded regression had 113 passes, 187 subtests, one vocabulary skip and one failed exact-phrase assertion. No test was loosened. This wording assertion is separate from the performance-based rejection. No new native WebView run.

**Decision.** Keep the original. The stronger held character score, fewer empty turns and shorter output are promising. Naturalness improved by only 0.10 on this review. Mixed multi-turn preferences, unsupported perception, unstable memory ownership, loss of technical detail and the incorrect protected result prevent a confident production improvement claim. Short input budgets leave ample room. Simple context overflow and admission cannot explain the failed ordinary turns. Native speaker and arithmetic failures are consistent with limitations in how the current model uses supplied evidence. Better instruction placement or more constrained sampling remain untested hypotheses. Prompt changes alone did not reliably preserve these behaviors.

Start commit `5f4db9436df33d0d6df5d2e105aea46a981347f0`. Final evidence commit `8d64fbb6ceace07b9900325c8725ff845d93ad3f`. Application tree unchanged at `0194d397d0e0652b063a1576c711de7f05157a3f`. The local closing documentation commit is the direct child of the evidence commit. Resolve its full ID with `git log -1 --format=%H -- docs/STEP7S7C_CHARACTER_INTELLIGENCE_HANDOFF.md`. No push, no other agents. The two unrelated modified files and original 6,321 untracked names were preserved.

**Rollback and restart.** No application rollback or settings migration is needed. All variants were installed only in a private export. To remove this research record, revert the phase's documentation commits newest first in a separate clean worktree. Avoid resetting the checkout. See [restart instructions](STEP7S7C_RESTART.md) for read-only checks. Reopening a future investigation requires fresh held prompts. Leave concurrency OFF for protected operation. Existing overrides and saved settings are unchanged.

## Remaining roadmap

- **7S7D** should reproduce recipe 320 with approved apricot, real reopen, a correct first recall and wrong subsequent owner. The quote was present in the recall prompt and absent in the follow-up on base. Distinguish selection from interpretation before changing retrieval. Also check jokes, corrections and pronoun ownership with and without quoted evidence.
- **7S7E** should separate worker generation from L1 synthesis using the printing case. Preserve the exact three totals and verify the runner-up comparison. Keep the older warehouse and Pine failures separate.
- **7S7F** should revisit empty speech, false perception and action claims, public process narration, missing details and stability on fresh tasks. Requalify concurrent character behavior only where resources permit. **7S8H-B** stays deferred unless new evidence justifies reopening.
- **7S9A–D** cover TTS selection, ANE feasibility, streaming integration and three-model runtime qualification. **Phase 10** covers endurance, security, recovery, packaging and release. The revised V1.0 goal is a local intelligent companion with voice output. No subsequent phase began.
