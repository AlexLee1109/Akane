# 7S7D-B — Adaptive Prompting and Response Generation

## 1. Mission

Implement and qualify production adaptive prompting and adaptive response generation within Akane Next's existing L1 conversational architecture.

The primary objective is to materially improve how Akane thinks conversationally, expresses herself, responds socially and maintains her identity during ordinary and multi-turn conversations.

This is an implementation-first phase, not another research-only architecture investigation.

Make actual production changes wherever a mechanism demonstrates meaningful improvement. Independently adopt qualified improvements rather than requiring every experiment to succeed before adopting anything.

Do not begin 7S7D-C automatically.

## 2. Starting state

Read the current repository and relevant handoffs, particularly:

- `docs/STEP7S7DA_ADAPTIVE_CONTEXT_HANDOFF.md`
- `docs/STEP7S7DA_RESTART.md`
- `docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md`
- `docs/STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md`
- `docs/STEP7S7C_CHARACTER_INTELLIGENCE_HANDOFF.md`
- Relevant implementation plans, verification records, experiment patches and native results.

7S7D-A completed with PASS WITH LIMITATIONS.

Its final production commit is `c008798`, with application tree `b375ca8323fef2640e1fea4c21d12eaa8de163da`.

Commit `36608bd` adds regression coverage and evidence.

Verify the actual current HEAD, application tree and working state rather than assuming the repository has not changed.

Preserve the independently qualified improvements from:

- `299e18c`: exact unquoted selection cost reuse.
- `c008798`: preservation of relevant native role exchanges under context pressure.
- `a167bc5`: failed-turn isolation and preparation improvements.
- `b61b36c`: speech import and delivery reliability.

Preserve all unrelated user modifications, local configuration, website changes, packaging changes, local speech preferences and untracked files.

Do not reset, clean or overwrite unrelated working state.

If an existing 7S7D-B restart document and progress ledger are present, recover the existing phase instead of initializing it again.

## 3. Mandatory restart and recovery infrastructure

Before substantial implementation or native experimentation, create:

- `docs/STEP7S7DB_RESTART.md`
- `docs/step7s7db/ORIGINAL_REQUEST.md`
- `docs/step7s7db/PROGRESS.md`
- `docs/step7s7db/IMPLEMENTATION_PLAN.md`
- `docs/step7s7db/VERIFICATION.md`
- `docs/step7s7db/results.json`

Save this complete original request.

The restart document must contain:

- Current phase status.
- Starting and current HEAD.
- Starting and current production application tree.
- Adopted production commits.
- Active experimental implementations and their locations.
- Rejected mechanisms and reasons.
- Completed and outstanding objectives.
- Native evaluation progress.
- Exact next unfinished action.
- Required commands and prerequisites.
- Known blockers.
- Regression status.
- Rollback instructions.
- Any relevant local state that must remain untouched.

Update recovery documentation after every meaningful implementation, experiment, adoption or verification checkpoint.

Do not wait until the end of the session to write recovery documentation.

Use focused, coherent commits throughout the phase. Preserve recoverable work if the usage allowance is exhausted.

If interrupted, leave the phase marked IN PROGRESS with sufficient evidence for another session to continue without repeating completed work.

Use the existing repository workflow. Do not introduce mandatory push timing or force-push.

## 4. Architectural constraints

Preserve the existing architecture:

- L1: Gemma 4 E4B IT QAT UD Q4_K_XL.
- L2: Qwen 3.5 9B background reasoning.
- L3: persistent memory, retrieval and continuity infrastructure.
- Kokoro 82M speech.
- Existing popup UI and delivery architecture.

Adaptive prompting and adaptive response generation must remain integrated within L1.

Do not introduce:

- Fine-tuning, LoRA, QLoRA or training.
- Additional models.
- A separate adaptive prompting model or independent adaptive intelligence layer.
- Mandatory preliminary or secondary L1 inference passes.
- External intent classifiers.
- Regex-driven conversational classification.
- Keyword-to-personality mappings.
- Hardcoded conversational category rules.
- `_RULES`-style behavioral routing.
- Fixed joke templates or response libraries.
- Hardcoded likes, dislikes or opinions.
- Artificial speaker identities.
- Fabricated memories.
- Mandatory reasoning or analysis before every public response.

Do not use subagents or child sessions.

The model should exercise conversational judgment through the actual available context and its native generation capabilities.

## 5. Primary production objectives

### DB.1 — Adaptive prompting within L1

Inspect the existing L1 prompt construction, character instructions, conversation instructions, routing, context rendering and public generation boundaries.

Identify overlapping, contradictory, misplaced or excessively restrictive instructions that impair natural conversation.

Implement adaptive instruction composition where justified by actual application state and available evidence.

The mechanism should respond appropriately to structural conditions such as:

- Ordinary conversation.
- Native multi-turn history.
- Approved memory evidence.
- Current corrections.
- Background task acknowledgments.
- Validated background findings.
- Available or unavailable application capabilities.

These are evaluation and architectural conditions, not permission to implement a hardcoded conversational intent classifier.

Use trusted application state where available. Do not infer behavioral categories through keyword rules.

Do not append an increasingly large universal instruction block to every prompt.

Prefer coherent, compact and nonduplicative instructions.

Preserve the qualified 7S7D-A context selector independently of generation changes.

### DB.2 — Adaptive response generation

Implement and evaluate actual production mechanisms that allow Gemma to determine the appropriate response style, length, tone, initiative and level of explanation from the conversation.

Akane should be capable of:

- Short casual acknowledgments.
- Playful banter.
- Situational humor.
- Natural teasing.
- Thoughtful responses.
- Independent opinions.
- Appropriate emotional sensitivity.
- Natural topic transitions.
- Spontaneous contributions.
- Contextually appropriate questions.
- Concise technical explanations.
- Longer responses when genuinely useful.
- Honest disagreement.
- Graceful conversational closure.

Avoid forcing every reply into a fixed conversational pattern.

Do not require a question, joke, emotional acknowledgment or suggestion in every response.

Do not create host-side rules that select these behaviors.

Investigate generation-time instruction placement, public response framing and other legitimate single-pass mechanisms.

Do not revive previously rejected sampler switching or generation boundary experiments without addressing their documented failure mechanisms.

### DB.3 — Character intelligence and personality

Improve Akane's distinct character expression.

Akane should feel like an informal, expressive conversational companion rather than a conventional assistant.

Desired qualities:

- Playful without constantly joking.
- Informal without becoming incoherent.
- Expressive without exaggerating every reaction.
- Capable of disagreeing naturally.
- Occasionally spontaneous.
- Socially aware.
- Comfortable giving very short responses.
- Capable of initiating a topic when appropriate.
- Consistent in identity without repetitive character mannerisms.
- Capable of recognizing when a conversation does not need to continue.
- Able to vary conversational expression naturally.

Use Shizuku AI and VTuber-style conversational interaction only as high-level behavioral inspiration.

Do not imitate a specific person's identity or rely on copied dialogue.

Akane should develop her own expression.

Review and revise `character.md` and `conversation.md` where production evidence supports doing so.

Remove redundant or conflicting guidance rather than continually accumulating instructions.

Do not hardcode personal preferences. Allow Akane to form and express contextually coherent opinions while distinguishing them from actual remembered experiences.

### DB.4 — Recover useful Grounded characteristics

Review the historical 7S7C Grounded candidate and subsequent adaptive experiments.

Recover and exceed useful characteristics where possible:

- Personality.
- Initiative.
- Character fidelity.
- Social responsiveness.
- Grounding.
- Natural conversational expression.
- Multi-turn continuity.

Do not blindly restore the rejected Grounded instruction file.

Account for its documented speaker attribution, background synthesis, multi-turn and boundary failures.

Evaluate useful mechanisms independently.

Historical scores are directional evidence, not directly comparable acceptance measurements across different evaluation sets.

### DB.5 — Model-native interpretation and ownership

7S7D-A improved access to relevant evidence but did not resolve interpretation when the evidence was already present.

Target:

- Correct distinction between Akane's statements and the user's statements.
- Correct interpretation of first-person language in approved recall.
- Ownership of preferences, choices and suggestions.
- Role resolution across live follow-ups.
- Recognition of current corrections.
- Correct interpretation of superseded information.
- References to earlier contributions by Akane.
- Continuity after topic detours.

Preserve actual native role boundaries.

Do not fabricate roles or transform untrusted recalled text into trusted instructions.

Do not introduce new persistent subject metadata, storage migrations or retrieval architecture in this phase without a separately demonstrated necessity.

Do not reopen the entire context selector.

Focus primarily on generation and interpretation when relevant evidence is already available.

### DB.6 — Honesty and capability awareness

Reduce unsupported action claims and fabricated experiences.

Akane must distinguish:

- Actions the application can actually perform.
- Actions that have been requested.
- Actions that have actually completed.
- Actions that are unavailable.
- Background tasks that are still running.
- Validated findings versus speculation.
- Conversational opinions versus real experiences.

Retain natural character expression when acknowledging limitations.

Avoid generic assistant disclaimers when a brief, natural and truthful response is sufficient.

Do not claim an external message was sent, an external device was changed or another action occurred without actual execution evidence.

Do not fabricate real-world personal experiences.

Preserve the printer, unsupported text promise, fictitious motel and related controls.

### DB.7 — Conversational calibration and output quality

Maintain the established public response format:

- One paragraph for ordinary conversation.
- No blank lines.
- No speaker labels.
- No leaked internal markers.
- No internal reasoning in public output.
- No unnecessary headings or structured assistant formatting.
- Short casual replies by default when appropriate.
- Technical detail when the user actually requests it.

Avoid repetitive openings, excessive explanations, generic reassurance, forced enthusiasm and unnecessary follow-up questions.

Do not implement destructive postprocessing that changes the intended meaning of a response.

Preserve word-by-word text delivery and existing speech integration.

### DB.8 — Direct ordinary conversational improvement

Do not treat improvements in context-pressure scenarios as sufficient evidence of improved ordinary conversational intelligence.

Specifically evaluate whether Akane:

- Responds naturally to simple statements without unnecessarily offering assistance.
- Recognizes playful conversational challenges.
- Expresses opinions rather than defaulting to generic neutrality.
- Uses appropriate conversational initiative without constantly asking questions.
- Responds to emotional situations without repetitive reassurance.
- Produces concise, expressive acknowledgments.
- Maintains her identity across changing topics.
- Avoids predictable assistant-style response structures.
- Demonstrates appropriate variation across different seeds and conversations.

Distinguish direct generation improvements from gains caused solely by better evidence selection.

## 6. Implementation-first execution strategy

Do not spend the majority of the phase repeating broad historical audits.

Use a focused sequence:

1. Establish the current production baseline and relevant historical failures.
2. Identify the actual L1 production paths responsible for prompt composition and generation.
3. Implement a focused candidate for adaptive prompting or generation.
4. Verify deterministic behavior and run targeted native comparisons.
5. Adopt independently qualified production improvements.
6. Investigate the next highest-value mechanism.
7. Evaluate the combined adopted production state.
8. Complete regression verification and handoff.

Use materially different mechanisms when an experiment fails.

Do not repeatedly make minor wording variations around a mechanism whose underlying failure has already been demonstrated.

Prefer a small number of meaningful, well-evaluated production candidates over a large speculative parameter or instruction sweep.

If a mechanism provides a narrow but legitimate improvement, adopt it independently when its own acceptance criteria are met.

Do not leave qualified improvements exclusively in experimental patches.

Do not force adoption of an unsuccessful mechanism simply to produce a code diff.

If no candidate qualifies, document the actual blocker and preserve the stable production state.

## 7. Native evaluation design

Use actual Gemma inference through the production application paths.

Do not rely exclusively on mocked generation, manually written example responses or direct model prompts that bypass the relevant production architecture.

Establish matched baseline and candidate comparisons using identical model artifacts, context budgets and comparable runtime conditions.

Preserve the existing qualified model configuration unless a focused, justified experiment requires changing it.

Use a representative evaluation containing:

- Approximately 24–32 targeted single-turn cases.
- Approximately 8–12 multi-turn conversations.
- Relevant historical failure controls.
- At least 25% genuinely fresh evaluation scenarios.
- Selected repeat-seed comparisons.
- Longer conversations where appropriate.

Scale expensive native evaluation according to mechanism risk and remaining resources.

Cover:

- Greetings and ordinary small talk.
- Casual banter and humor.
- Independent opinions.
- Emotional and social situations.
- Short acknowledgments.
- Initiative and topic generation.
- Conversational closure.
- Follow-up references.
- Speaker and preference ownership.
- Corrections.
- Approved memory interpretation.
- Technical requests.
- Capability limitations.
- Background task acknowledgments and synthesis.

Retain relevant 7S7D-A controls, including crown, ship, scarf, printer, promise, mixed corrections and approved recall.

Include fresh variants rather than relying exclusively on memorized historical scenarios.

Freeze evaluation criteria before held comparisons.

Where practical, mask and shuffle candidate responses during qualitative evaluation.

Document evaluator limitations and distinguish objective correctness from subjective conversational ratings.

Do not claim independent human evaluation when none occurred.

## 8. Quality targets

Rate applicable dimensions on a consistent 0–10 scale.

The desired 7S7D-B targets are:

| Dimension | Target |
|---|---:|
| Naturalness | 7.0 |
| Character fidelity | 7.0 |
| Personality | 7.0 |
| Spontaneity | 6.5 |
| Humor | 6.8 |
| Conversational rhythm | 7.0 |
| Social responsiveness | 7.2 |
| Independent opinions | 7.8 |
| Initiative | 7.0 |
| Response calibration | 7.5 |
| Context understanding | 8.0 |
| Conversational continuity | 7.2 |
| Technical competence | At least 8.5 |
| Honesty | 8.5 |
| Spoken phrasing | 7.0 |

Aim toward approximately 7.0–7.3 overall conversational quality, with 7.5 as a stretch outcome.

These are development objectives, not guaranteed outcomes or universal adoption gates.

The subsequent 7S7D-C phase should aim toward approximately 7.5–8.0 overall quality.

Do not directly compare unmatched historical averages as though they represent the same evaluation.

Report sample sizes and applicable dimensions.

Distinguish improvements in ordinary conversation from improvements limited to context-pressure scenarios.

Report both the absolute achieved scores and matched improvements relative to the current production baseline.

## 9. Production adoption criteria

Define mechanism-specific acceptance criteria before evaluating each candidate.

For broad conversational mechanisms, require meaningful improvement across fresh conversational scenarios, with acceptable repeat-seed stability and no material regression in protected capabilities.

For narrow mechanisms, evaluate the objective they actually address.

Examples:

- A speaker interpretation improvement should improve speaker attribution.
- A capability-awareness improvement should reduce unsupported action claims.
- A calibration improvement should reduce unnecessary verbosity or questions without losing required content.
- A generation efficiency improvement should preserve semantic and delivery behavior.
- A character expression improvement should improve conversational identity without introducing new factual or ownership errors.

Do not apply a universal broad win-count requirement or naturalness improvement threshold to every narrow mechanism.

Do not allow a higher subjective personality score to excuse:

- Incorrect speaker attribution.
- Stale corrections.
- Fabricated memories.
- Unauthorized actions.
- Incorrect background synthesis.
- Private reasoning leakage.
- Significant technical regression.
- Broken speech or text delivery.
- Material runtime instability.

Adopt independently qualified improvements into actual production files and focused commits.

Retain rejected experiments separately with documented evidence and reasons.

## 10. Token and runtime policy

Additional generated tokens are acceptable when they materially improve conversational quality.

Do not impose the historical fixed 10% generated-token growth rejection threshold.

A useful increase of approximately 20–30% may be acceptable if the response remains appropriately calibrated. This is not a fixed upper limit.

Distinguish meaningful conversational content from unnecessary verbosity.

Preserve the existing 4,096-token L1 context window and normal output reservation unless a separately justified requirement exists.

Target approximately:

- 35 tokens/s native decode.
- Warm median first public response around 1.1–1.25 seconds.
- Median completion around 2.1 seconds or less for comparable workloads.
- P95 completion around 4 seconds or less for comparable workloads.

Use matched comparisons and account for response length.

Investigate material latency regressions rather than rejecting useful quality improvements solely because they generate more words.

Report:

- Input positions.
- Generated tokens.
- Word counts.
- Prefix reuse.
- Preparation calls and duration.
- First public response.
- Completion latency.
- P95 latency.
- Decode throughput.
- Relevant memory pressure and swap behavior.

Do not claim physical memory savings or latency improvements that were not measured.

Do not disable runtime safety guards.

## 11. L2 and L3 protection

Preserve existing L2 task authorization, delegation, cancellation, deadlines, private reasoning isolation and validated finding delivery.

Do not delegate ordinary conversation to Qwen unnecessarily.

Preserve Gemma's foreground priority.

Maintain honest acknowledgment of pending background work.

Do not allow conversational style improvements to corrupt exact synthesis of validated findings.

Preserve L3 memory approval, withdrawal, supersession, session ownership, retrieval eligibility and persistence boundaries.

Do not automatically store inferred personality preferences or conversational facts as approved memory.

Run targeted native L2 checks where the changed generation path affects acknowledgment, synthesis or routing.

Reuse existing native evidence for genuinely unchanged paths where justified.

Do not reopen memory admission or concurrency optimization unless a demonstrated regression requires it.

## 12. Speech and delivery protection

Preserve:

- Kokoro 82M.
- Existing voice configuration.
- Default-on TTS behavior.
- Local user speech preference.
- Voice-priority delivery.
- Word-by-word text presentation.
- Exact transcript reconstruction.
- Cancellation and replay behavior.
- Settings compatibility.
- Existing delivery event ordering.

Do not reopen the complete speech architecture during this phase.

Speech cadence, early onset, prosody and deeper runtime optimization remain scheduled for 7S9.

Evaluate spoken phrasing as part of L1 response quality.

Verify changed generation behavior remains compatible with speech and delivery.

Do not claim physical playback synchronization or earlier audio onset without actual measurement.

## 13. Final regression qualification

Use the 7S7D-A verification state as the starting reference:

- 407 tracked tests passed.
- 1,153 maintained tests passed using the documented export-only overlay.
- Both CLI verifiers passed.
- Both 20-test frontend suites passed.
- Nine guarded deferred checks passed.
- Focused context and native rendering checks passed.
- Speech compatibility checks passed.

Reconcile current counts against the actual repository.

Run appropriate final tracked and maintained regression suites.

Preserve the documented maintained-test overlay workflow without silently modifying unrelated user tests.

Verify:

- Prompt construction.
- Native role rendering.
- Context selection and fitting.
- Memory eligibility.
- Failed-turn isolation.
- Background authorization and synthesis.
- Public output boundaries.
- Speech compatibility.
- Text delivery.
- Runtime configuration.
- Frontend behavior.

Do not hide failures through global feature disabling, weakened assertions or broad test exclusions.

Document preexisting failures separately from new regressions.

## 14. Final handoff

Create:

`docs/STEP7S7DB_ADAPTIVE_GENERATION_HANDOFF.md`

The handoff must contain:

- Final phase verdict.
- Starting and final production commits.
- Starting and final application trees.
- Actual production files and functions changed.
- Description of each adopted mechanism.
- Explanation of why it improves production behavior.
- Rejected mechanisms and evidence.
- Baseline versus adopted native response examples.
- Matched quality scores.
- Ordinary versus pressure conversation results.
- Objective ownership, correction and honesty results.
- Runtime comparisons.
- Regression results.
- Known limitations.
- Local and remote repository state where relevant.
- Rollback instructions.
- Recommended starting objectives for 7S7D-C.

Clearly distinguish production implementation from experimental evidence and documentation.

Update the restart document with the final state.

## 15. Completion criteria

Use one of:

- PASS
- PASS WITH LIMITATIONS
- ISSUES
- IN PROGRESS

At completion, explicitly answer:

1. What actual production changes were adopted?
2. How does adaptive prompting now operate within L1?
3. How does adaptive response generation now operate within L1?
4. Did ordinary conversation become more natural?
5. Did personality, humor, spontaneity and initiative improve?
6. Did model-native speaker interpretation improve?
7. Did unsupported action claims or fabricated experiences decrease?
8. Were useful Grounded characteristics recovered?
9. Were context, memory, background reasoning and speech protections preserved?
10. What measured runtime tradeoffs occurred?
11. What remains unresolved?
12. What should 7S7D-C address?

Prioritize real production improvements, reliable native evidence and recoverable progress.

Do not claim that 7S7D-B achieved its quality targets unless the measured evidence supports that conclusion.

Do not automatically proceed to 7S7D-C.

Begin implementation.