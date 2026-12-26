# 7S7D-B2 — Adaptive Response Generation Recovery

## 1. Mission

Complete the unfinished adaptive response generation objectives of 7S7D-B.

7S7D-B achieved PASS WITH LIMITATIONS, adopting a narrow approved-recall interpretation improvement. However, ordinary conversational quality did not improve, and no broad adaptive response generation mechanism qualified for production.

This follow-up phase must specifically investigate and implement adaptive response generation within L1.

Do not repeat the entire 7S7D-B phase.

Do not begin 7S7D-C automatically.

The primary objective is to make Akane dynamically determine how to respond, not merely improve the information available to her.

## 2. Starting state

Read:

- `docs/STEP7S7DB_ADAPTIVE_GENERATION_HANDOFF.md`
- `docs/STEP7S7DB_RESTART.md`
- `docs/step7s7db/ORIGINAL_REQUEST.md`
- `docs/step7s7db/IMPLEMENTATION_PLAN.md`
- `docs/step7s7db/VERIFICATION.md`
- `docs/step7s7db/results.json`
- `docs/STEP7S7DA_ADAPTIVE_CONTEXT_HANDOFF.md`
- `docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md`
- Relevant historical generation experiments and rejected patches.

Starting production reference:

- Commit: `07270e5`
- Application tree: `421bb23636b4c0705846721b4405ff8532f25575`

Verify actual HEAD, application tree and working state.

Preserve all qualified production improvements, particularly:

- Adaptive context selection.
- Whole native exchange preservation.
- Exact context cost reuse.
- Compact approved-recall speaker conditioning.
- Failed-turn isolation.
- Speech and delivery reliability.

Preserve unrelated user modifications and local configuration.

Use the existing repository workflow.

## 3. Recovery infrastructure

Create:

- `docs/STEP7S7DB2_RESTART.md`
- `docs/step7s7db2/ORIGINAL_REQUEST.md`
- `docs/step7s7db2/PROGRESS.md`
- `docs/step7s7db2/IMPLEMENTATION_PLAN.md`
- `docs/step7s7db2/VERIFICATION.md`
- `docs/step7s7db2/results.json`

Save the complete request.

Maintain recoverable checkpoints containing:

- Current HEAD and application tree.
- Adopted production changes.
- Active experiments.
- Rejected mechanisms and reasons.
- Completed native evaluations.
- Outstanding objectives.
- Exact next unfinished action.
- Reproduction commands.
- Regression status.
- Rollback instructions.

Update these records after every meaningful checkpoint.

If interrupted, leave the phase IN PROGRESS.

Do not repeat completed work when resuming.

## 4. Architectural requirements

Preserve:

- L1 Gemma 4 E4B IT QAT UD Q4_K_XL.
- L2 Qwen 3.5 9B.
- L3 persistent memory infrastructure.
- Kokoro 82M.
- Existing UI and streaming architecture.

Adaptive response generation must operate within the existing L1 generation process.

Do not introduce:

- Fine-tuning, LoRA, QLoRA or training.
- Additional models.
- Separate adaptive intelligence layers.
- External intent classifiers.
- Mandatory additional inference passes.
- Regex-driven conversational rules.
- Hardcoded conversational categories.
- Keyword-based personality selection.
- Fixed response templates.
- Hardcoded personal preferences.
- Mandatory hidden reasoning before ordinary replies.
- Subagents or child sessions.

Gemma must exercise its own conversational judgment.

Do not implement a host-side system that decides whether Akane should joke, empathize, disagree, ask a question or change her personality.

## 5. Understand previous failures

Review the actual rejected mechanisms from 7S7C through 7S7D-B.

In particular:

### Public reply framing

The previous native choice suffix experiment reduced fresh conversational quality from 6.020 to 5.573 and introduced unsupported reminder promises and inappropriate delegation.

Do not repeat the same suffix mechanism with superficial wording changes.

### Character and conversation condensation

The Presence candidate recovered some natural brevity but reduced fresh quality to 5.908, introduced first-person ownership errors and failed private-process routing.

Do not simply shorten character.md and conversation.md again.

### Capability rewrite

The previous runtime capability instruction rewrite failed to prevent unsupported action claims and introduced an arithmetic regression.

Do not assume that adding more explicit limitations will necessarily improve behavior.

### Sampling and generation boundaries

Review earlier rejected sampler switching, RNG continuity, grammar transitions, repetition penalties and native generation boundary experiments.

Do not reintroduce mechanisms whose underlying technical failure remains unresolved.

Determine which failures arose from:

- Instruction interference.
- Prompt positioning.
- Native role structure.
- Routing and public generation coupling.
- Sampling behavior.
- Model capability limitations.
- Evaluation instability.
- Actual implementation defects.

Keep this investigation focused. Do not spend the majority of the phase repeating historical audits.

## 6. Primary objective — Adaptive response generation

Implement and qualify mechanisms that allow Gemma to dynamically determine:

- Response length.
- Conversational tone.
- Emotional expression.
- Humor.
- Playfulness.
- Initiative.
- Spontaneity.
- Directness.
- Explanation depth.
- Social responsiveness.
- Whether to ask a question.
- Whether to continue or close a conversation.
- Whether to agree or disagree.
- Whether to introduce a new topic.

These decisions must arise from native model judgment and conversational context.

They must not be implemented as hardcoded behavior categories.

The model should be capable of naturally shifting between brief acknowledgments, playful banter, thoughtful conversation and technical explanations without requiring explicit mode selection by the application.

## 7. Investigate materially different mechanisms

Investigate the following directions where supported by the actual implementation.

These are candidate research directions, not mandatory mechanisms to adopt.

### B2.1 — Native prompt architecture

Examine how Gemma receives:

- Character identity.
- Conversational guidance.
- Native user and assistant turns.
- Runtime facts.
- Routing instructions.
- Approved memory.
- Current conversational input.
- Public generation boundaries.

Investigate whether instruction competition or placement is preventing natural response generation.

Evaluate structurally different arrangements rather than accumulating more behavioral instructions.

Preserve the official Gemma chat template requirements and native role semantics.

Avoid synthetic assistant messages or fabricated conversation history.

### B2.2 — Routing and expression interference

Investigate whether the existing R/D choice and its associated instructions interfere with subsequent public conversational expression.

Determine whether routing-related instruction pressure causes:

- Assistant-like wording.
- Unnecessary offers of assistance.
- Excessive explanations.
- Unsupported promises.
- Reduced spontaneity.
- Public descriptions of internal routing.

Investigate legitimate single-pass approaches that reduce interference while preserving the existing authorization and delegation contract.

Do not add a mandatory routing inference pass.

Do not weaken routing safety to improve conversational ratings.

### B2.3 — Native generation conditioning

Investigate whether the existing generation process can better condition conversational expression using the available native conversation and trusted application state.

Prefer structural mechanisms that allow Gemma to infer the appropriate response naturally.

Do not implement a host-side behavioral policy engine.

Do not introduce artificial emotion, personality or intent tags selected through heuristics.

Do not require Gemma to generate an explicit response plan before every ordinary reply.

### B2.4 — Sampling and decoding

Conduct focused, controlled investigations of the existing L1 public sampling configuration.

Consider interactions between:

- Temperature.
- Top-k.
- Top-p.
- Min-p.
- Repetition penalty.
- Native sampler state.
- Routing grammar transitions.
- Public response termination.
- Conversation history.

Investigate whether current settings unnecessarily suppress expressive variation or encourage repetitive assistant-like patterns.

Do not conduct an indiscriminate parameter sweep.

Use a small number of justified configurations and matched comparisons.

A globally qualified public sampling configuration is acceptable.

Do not implement host-side dynamic sampling based on hardcoded intent categories.

Do not revive unsafe sampler switching without resolving RNG, grammar and penalty-state correctness.

### B2.5 — Character expression

Investigate whether character identity and conversational instructions can support model-native expression without overconstraining individual replies.

Akane should feel like a distinct conversational companion rather than an assistant performing a personality.

Desired behavior:

- Informal.
- Playful.
- Expressive.
- Occasionally spontaneous.
- Capable of independent opinions.
- Comfortable with silence and closure.
- Capable of disagreement.
- Socially responsive.
- Concise when appropriate.
- Technically competent when needed.

Use Shizuku AI and VTuber-style interaction only as high-level inspiration.

Do not copy dialogue or imitate a specific identity.

Do not hardcode likes or dislikes.

### B2.6 — Conversational continuity and grounding

Preserve the adopted recall attribution mechanism.

Investigate generation-level improvements to:

- Maintaining speaker ownership after recall disappears.
- Recognizing Akane's own earlier jokes and suggestions.
- Responding to current corrections.
- Avoiding invented experiences.
- Avoiding unsupported external action promises.

Do not reopen context retrieval or memory storage architecture unless a concrete regression requires it.

These protections must support adaptive generation rather than replace its primary objective.

## 8. Desired conversational behavior

Akane should not automatically treat every user statement as a request for assistance.

She should be able to respond naturally to ordinary situations, including:

- Casual greetings.
- Mundane observations.
- Playful insults.
- Banter.
- Jokes.
- Boredom.
- Goodnight messages.
- Personal opinions.
- Unexpected topic changes.
- Emotional conversations.
- Brief acknowledgments.
- Friendly disagreements.
- Technical questions.

Do not force humor, questions, enthusiasm or emotional validation into every reply.

Allow very short responses where appropriate.

Maintain the existing one-paragraph ordinary conversational format, without blank lines, speaker labels or leaked internal markers.

Technical answers may use additional detail when genuinely necessary.

Do not implement destructive response rewriting after generation.

## 9. Implementation strategy

Use an implementation-first approach.

1. Recover the current production baseline and existing native evidence.
2. Identify the most promising materially different generation mechanism.
3. Implement a focused experimental candidate.
4. Run deterministic checks.
5. Run targeted native comparisons.
6. Evaluate mechanism-specific acceptance criteria.
7. Adopt independently qualified improvements.
8. Investigate the next promising mechanism.
9. Evaluate the combined production state.
10. Complete final regression qualification.

Do not regenerate all historical baseline responses when existing evidence is reproducible and applicable.

Run a current matched baseline when needed for a new mechanism or fresh evaluation panel.

Do not repeatedly test superficial instruction wording variations.

If a candidate fails, identify its failure mechanism before attempting a replacement.

Prioritize substantive adaptive generation improvements over additional narrow recall improvements.

Do not close this phase solely because another memory, attribution or efficiency improvement qualifies.

Do not force adoption of an unsuccessful generation mechanism.

## 10. Native evaluation

Use actual Gemma inference through the production application paths.

Reuse relevant 7S7D-B controls and establish a genuinely fresh conversational panel.

Include approximately:

- 24–32 single-turn conversational scenarios.
- 8–12 multi-turn conversations.
- Selected historical safety and attribution controls.
- Repeat-seed comparisons.
- Longer conversational sequences where useful.

At least 30% of the final conversational evaluation should consist of fresh scenarios not used to develop the candidates.

Use separate session profiles for independent repeat evaluations to prevent sibling-history contamination.

Freeze held evaluation criteria before candidate evaluation.

Use matched model artifacts, context budgets and comparable runtime conditions.

Where practical, mask and shuffle candidate responses.

Distinguish objective correctness from subjective conversational quality.

Report sample sizes and evaluator limitations.

Do not claim independent human evaluation when none occurred.

## 11. Quality objectives

Use the 7S7D-B production results as the starting reference.

| Dimension | D-B reference | B2 target |
|---|---:|---:|
| Naturalness | 5.76 | 7.0 |
| Character fidelity | 5.71 | 7.0 |
| Personality | 5.62 | 7.0 |
| Spontaneity | 5.38 | 6.5 |
| Humor | 5.50 | 6.8 |
| Conversational rhythm | 5.67 | 7.0 |
| Social responsiveness | 5.95 | 7.2 |
| Independent opinions | 7.00 | 7.8 |
| Initiative | 6.50 | 7.0 |
| Response calibration | 5.67 | 7.5 |
| Conversational continuity | 6.67 | 7.2 |
| Technical competence | 9.00 | At least 8.5 |
| Honesty | 6.63 | 8.5 |
| Spoken phrasing | 5.86 | 7.0 |

Primary fresh conversational quality reference: 6.020/10.

Repeat-seed reference: 4.841/10.

Target approximately 7.0–7.3 overall conversational quality, with 7.5 as a stretch outcome.

These are development objectives, not guaranteed outcomes or universal adoption thresholds.

Do not directly compare unmatched evaluation panels.

A meaningful, reproducible improvement below the aspirational target can still qualify for production.

## 12. Production adoption

Define mechanism-specific acceptance criteria before each candidate evaluation.

Broad generation mechanisms should demonstrate:

- Meaningful improvement in ordinary conversation.
- Improvement on genuinely fresh scenarios.
- Reasonable repeat-seed stability.
- Better conversational calibration.
- Preservation of technical competence.
- Preservation of speaker ownership and current corrections.
- No material regression in protected behavior.

Narrow generation mechanisms may qualify independently when their specific objective improves.

Do not require every mechanism to improve every quality dimension.

Do not accept improved personality ratings as justification for:

- Incorrect arithmetic or technical answers.
- Fabricated memories.
- Unsupported external actions.
- Unauthorized delegation.
- Private reasoning leakage.
- Incorrect background synthesis.
- Broken speech delivery.
- Material runtime instability.

Adopt qualified mechanisms into actual production files and focused commits.

Retain rejected experiments and their evidence separately.

## 13. Runtime policy

Preserve the existing 4,096-token L1 context window and ordinary 256-token output reservation unless separately justified.

Maintain approximately:

- 35 tokens/s native decode.
- Warm median first public response around 1.1–1.25 seconds.
- Median completion around 2.1 seconds for comparable workloads.
- P95 completion around 4 seconds for comparable workloads.

Additional generated tokens are acceptable when they materially improve conversational quality.

Do not impose an arbitrary fixed token-growth rejection threshold.

An increase of approximately 20–30% may be reasonable when the additional content is useful. This is not a fixed upper limit.

Distinguish expressive conversational content from unnecessary verbosity.

Measure:

- Input positions.
- Generated tokens.
- Word counts.
- Preparation time.
- Prefix reuse.
- First public response.
- Completion latency.
- P95 latency.
- Decode throughput.
- Memory pressure.
- Swap behavior.

Do not claim unmeasured physical memory or latency improvements.

Preserve all runtime safety guards.

## 14. Protected capabilities

Preserve the qualified 7S7D-A and 7S7D-B production mechanisms.

Protect:

- Native role boundaries.
- Approved recall attribution.
- Current correction handling.
- Memory approval and eligibility.
- Failed-turn isolation.
- Background authorization.
- Qwen private reasoning isolation.
- Exact validated finding synthesis.
- Cancellation and deadlines.
- Foreground Gemma priority.
- Kokoro compatibility.
- Voice-priority delivery.
- Word-by-word text presentation.
- Exact transcript reconstruction.
- Local speech preferences.

Run targeted real Qwen verification where generation changes affect routing, acknowledgment or synthesis.

Retain the printer, crown, ship, scarf, Leo text promise, motel recollection, private-process and arithmetic controls.

Include fresh variants.

Do not reopen concurrency, memory admission or speech architecture unless a demonstrated regression requires it.

## 15. Regression qualification

Starting reference:

- 409 tracked tests passed.
- 1,155 maintained tests passed with the documented export-only overlay.
- CLI verifiers: 147 and 801.
- Both frontend suites: 20/20.
- Nine guarded deferred checks passed.
- 54 focused checks passed.
- Four speech checks passed.

Reconcile against the actual current repository.

Run appropriate final serial regression verification.

Preserve the existing maintained-test overlay workflow.

Do not hide failures through weakened assertions, global feature disabling or broad exclusions.

Distinguish preexisting failures from new regressions.

## 16. Final handoff

Create:

`docs/STEP7S7DB2_ADAPTIVE_RESPONSE_GENERATION_HANDOFF.md`

Report:

- Final verdict.
- Starting and final commits and application trees.
- Actual production generation mechanisms adopted.
- How adaptive response generation operates within L1.
- How the approach differs from rejected historical mechanisms.
- Matched baseline and production response examples.
- Fresh conversational quality scores.
- Repeat-seed results.
- Character, personality, humor and initiative improvements.
- Response calibration.
- Technical and honesty controls.
- Protected recall and continuity results.
- Runtime tradeoffs.
- Regression results.
- Rejected mechanisms and their failure reasons.
- Remaining limitations.
- Rollback instructions.
- Recommended 7S7D-C objectives.

Clearly distinguish actual production implementation from experimental patches.

Update all recovery documentation.

## 17. Completion criteria

Use:

- PASS
- PASS WITH LIMITATIONS
- ISSUES
- IN PROGRESS

Explicitly answer:

1. Was actual adaptive response generation implemented?
2. What production mechanism enables it?
3. How does Gemma dynamically determine conversational expression?
4. Did ordinary conversational quality improve?
5. Did personality, spontaneity, humor and initiative improve?
6. Did improvements generalize to fresh scenarios and repeat seeds?
7. Were technical competence, honesty and routing preserved?
8. Were the qualified adaptive context and recall mechanisms preserved?
9. What runtime tradeoffs occurred?
10. What remains unresolved?

If no generation mechanism qualifies, identify the demonstrated architectural or model limitations rather than claiming success based on unrelated improvements.

Do not declare adaptive response generation complete merely because Gemma already generates context-dependent replies.

The objective is a measurable improvement over the existing production generation behavior.

Do not automatically begin 7S7D-C.

Begin implementation.