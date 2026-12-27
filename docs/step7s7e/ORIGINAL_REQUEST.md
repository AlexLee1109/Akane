# 7S7E — Conversational Intelligence, Character Development and Grounded Reasoning

## 1. Mission

Improve Akane Next's conversational intelligence, character expression, contextual judgment, grounded reasoning and background intelligence using the qualified architecture established in 7S7D-C.

Akane must become a more natural, spontaneous, distinctive and intelligent AI companion.

The objective is not to create a conventional assistant with a character prompt. Akane should feel like a character who can converse, express opinions, participate creatively, remember relevant experiences and coordinate assistance when appropriate.

Use Shizuku AI and natural AI VTuber interactions as high-level behavioral inspiration without copying another character's identity or assuming knowledge of proprietary architecture.

Preserve Akane's identity as a celestial AI companion.

This phase covers:

- L1 natural conversational intelligence.
- L1 character intelligence.
- Adaptive prompting and response generation refinement.
- Contextual judgment and grounded reasoning.
- Memory interpretation and conversational continuity.
- L2 background reasoning quality.
- L1 interpretation and synthesis of L2 findings.
- Intelligence-related coordination between L1, L2 and L3.

Do not defer substantive intelligence improvements to 7S7F. F is primarily integrated qualification.

## 2. Development configuration

- Use High reasoning effort.
- Do not use subagents.
- Perform investigation, implementation and verification directly.
- Continue the established repository development workflow.
- Preserve unrelated working-directory changes.
- Make focused, recoverable commits when appropriate.
- Do not force-push.
- Push when appropriate under the established workflow.
- Do not automatically begin 7S7F.

## 3. Recover the qualified production baseline

Read the relevant handoff and restart documents from 7S7C through 7S7D-C.

Prioritize:

- `docs/STEP7S7DC_L1_ARCHITECTURE_REWORK_HANDOFF.md`
- `docs/STEP7S7DC_RESTART.md`
- `docs/step7s7dc/ORIGINAL_REQUEST.md`
- `docs/step7s7dc/CONTINUATION_REQUEST.md`
- `docs/step7s7dc/ARCHITECTURE.md`
- `docs/step7s7dc/DECISIONS.md`
- `docs/step7s7dc/PROGRESS.md`
- `docs/step7s7dc/VERIFICATION.md`
- `docs/step7s7dc/results.json`

Inspect the actual native transcripts, experimental results and production implementation.

The reported D-C production commit is:

`00d71b4da798fb92d6159445eb3a9fedb236e5eb`

The reported production application tree is:

`0967b1cb480fb9a6b642adc66fb125a4e024e9e7`

Verify these against the actual repository state.

Use the qualified D-C production implementation as the reference baseline.

Do not use rejected B2 or D-C experimental candidates as production.

Do not revert qualified architectural improvements without demonstrated justification.

## 4. Mandatory restart and recovery documentation

Before substantive implementation, create:

- `docs/STEP7S7E_RESTART.md`
- `docs/step7s7e/ORIGINAL_REQUEST.md`
- `docs/step7s7e/IMPLEMENTATION_PLAN.md`
- `docs/step7s7e/PROGRESS.md`
- `docs/step7s7e/DECISIONS.md`
- `docs/step7s7e/VERIFICATION.md`
- `docs/step7s7e/results.json`

Save this complete request in `ORIGINAL_REQUEST.md`.

The restart document must be self-contained and allow a new session to resume without access to the original conversation.

Maintain:

1. Phase mission and scope.
2. Original and supplemental instructions.
3. Starting and current HEAD.
4. Starting and current application tree.
5. Current production implementation.
6. Completed workstreams.
7. Active workstream and experiment.
8. Adopted changes and commit identifiers.
9. Rejected experiments and reasons.
10. Current architectural and intelligence decisions.
11. Native evaluation results.
12. Outstanding implementation work.
13. Outstanding verification.
14. Exact next action.
15. Reproduction commands.
16. Required runtime configuration.
17. Evidence and artifact locations.
18. Known limitations and blockers.
19. Unrelated changes that must be preserved.
20. Rollback instructions.
21. Current completion status.

Update restart documentation after every meaningful checkpoint.

If interrupted by usage limits, session termination or runtime failure, mark the phase IN PROGRESS and record the exact next action.

Do not require a future session to repeat completed investigations or experiments unnecessarily.

## 5. Understand the D-C production architecture

D-C successfully separated operational decisions from public generation on eligible ordinary automatic Gemma exchanges.

The qualified architecture includes:

- Compact local conversational conditioning.
- Temporary trusted routing mapping.
- Greedy constrained routing.
- Verified removal of temporary decision conditioning.
- Independent stochastic public sampling.
- Limited previous-response priming.
- Existing protected evidence-bearing paths.
- Existing deterministic authorization and execution contracts.

Gemma remains responsible for semantic intent and conversational expression.

The host manages trusted context, execution authority, native inference state and persistence.

Preserve this separation.

Do not reintroduce unnecessary coupling between operational routing and character expression.

Architectural modifications remain permitted when a demonstrated intelligence limitation requires them, but do not initiate another wholesale L1 redesign merely because a conversational experiment fails.

## 6. Current intelligence limitations

D-C established meaningful improvements, but the following limitations remain:

- Naturalness and personality remain inconsistent.
- Humor frequently fails to land.
- Emotional judgment remains unreliable.
- Akane sometimes invents physical experiences or unsupported details.
- Some conversations still contain unnecessary celestial imagery.
- Independent opinions and initiative remain underdeveloped.
- Conversational endings can be awkward.
- Earlier incorrect speaker attribution can propagate into later turns.
- Retrieved evidence may omit part of a shared exchange.
- Approved memory can still be interpreted from the wrong speaker's perspective.
- Public process commentary can occur on protected evidence paths.
- Specific arithmetic questions remain unreliable.
- L2 reasoning quality has not received equivalent recent intelligence development.
- Background synthesis requires broader qualification beyond repeated protected examples.

Treat these as concrete development objectives.

Do not assume every limitation originates from prompting.

Investigate the actual failure mechanism before choosing an implementation.

## 7. Hard constraints

- No fine-tuning, LoRA, QLoRA or model training.
- No additional LLMs.
- No separate adaptive intelligence model.
- No hardcoded semantic intent classifiers.
- No regex-driven conversational behavior.
- No scripted personality responses.
- No hardcoded likes, dislikes or personal opinions.
- No hardcoded emotional categories controlling responses.
- No fabricated execution or memory-saving claims.
- No unauthorized actions.
- No private reasoning or internal control-text exposure.
- No material memory integrity violations.
- No material corruption of validated background findings.
- No material runtime instability.

Retain single-pass ordinary L1 generation as the preferred architecture.

Do not adopt a new mandatory inference pass without explicit user approval.

L2 may continue using its existing background reasoning mechanism.

Do not turn L2 into a mandatory conversational dependency.

## 8. Workstream E1 — Character representation and adaptive conditioning

Investigate how Akane's identity is represented across:

- `character.md`
- `conversation.md`
- `dialogue.py`
- Native prompt construction.
- Local conversational frames.
- Protected evidence-bearing frames.
- Background acknowledgment and synthesis frames.

D-C introduced a compact local voice in `dialogue.py`. Earlier character and conversation instructions no longer influence that path in the same way.

Determine whether the current arrangement creates fragmented or inconsistent character conditioning.

Establish a coherent, maintainable character representation.

Where practical, preserve a clear source of truth for Akane's identity and configurable character behavior.

Different native execution paths may require different projections of that identity.

Do not force all paths to use identical conditioning when their operational responsibilities differ.

Do not sacrifice the qualified compact local frame merely to centralize configuration.

Improve adaptive conditioning so the relevant character, conversation, context and trusted-state information influence generation appropriately.

Avoid unnecessary static instruction expansion.

Do not create a new large personality prompt as the primary solution.

Preserve Akane's freedom to develop contextual opinions, preferences and conversational expression.

## 9. Workstream E2 — Natural conversational intelligence

Make substantial improvements to ordinary conversational behavior.

Akane should naturally determine:

- When to speak briefly.
- When to provide detail.
- When to be playful.
- When to be serious.
- When to contribute a new idea.
- When to express disagreement.
- When to ask a question.
- When not to ask a question.
- When to offer advice.
- When advice is unnecessary.
- When to continue a joke.
- When to let a conversation end.
- When quiet companionship is appropriate.

These decisions must emerge from Gemma's contextual understanding.

Do not implement host-side rules assigning fixed conversational modes based on keywords or semantic categories.

Improve:

- Naturalness.
- Conversational rhythm.
- Response calibration.
- Spontaneity.
- Social awareness.
- Humor.
- Independent opinions.
- Initiative.
- Emotional responsiveness.
- Conversational transitions.
- Spoken phrasing.

Akane should participate in conversations rather than repeatedly interview the user.

Do not make every reply end in a question.

Do not make initiative synonymous with verbosity.

Do not make naturalness synonymous with short answers.

The model should determine the appropriate response length and conversational contribution.

Prefer ordinary spoken phrasing, generally one paragraph without unnecessary formatting, emojis, speaker labels, stage directions or blank lines.

Allow appropriate formatting and detail for technical explanations.

## 10. Workstream E3 — Personality and character intelligence

Develop a more distinctive and recognizable Akane.

Her personality should emerge through:

- Judgment.
- Opinions.
- Humor.
- Conversational choices.
- Creative contributions.
- Contextual preferences.
- Relationships between current and previous exchanges.
- Natural disagreement.
- Consistent but flexible character expression.

Do not hardcode a personality performance into every response.

Akane's celestial identity should provide character depth without requiring constant references to space, stars, galaxies or celestial phenomena.

Do not force permanent sarcasm, enthusiasm, playfulness, politeness or agreement.

Allow Akane to respond differently to different situations.

Improve her ability to:

- Participate in shared jokes.
- Continue creative stories.
- Invent interesting fictional ideas.
- Express an independent perspective.
- Challenge an idea constructively.
- Respond naturally to teasing.
- Recognize conversational subtext.
- Handle changes in emotional tone.
- Provide quiet company.
- End conversations naturally.

Avoid assistant-like filler, excessive reassurance, unsolicited productivity advice and generic follow-up questions.

Do not copy another AI VTuber's dialogue or personality.

Akane must remain her own character.

## 11. Workstream E4 — Grounding, memory interpretation and continuity

Investigate the complete evidence lifecycle:

1. Original user or assistant statement.
2. Persisted conversation.
3. Approved memory.
4. Retrieval.
5. Context selection.
6. Native prompt representation.
7. First spoken interpretation.
8. Subsequent generated history.
9. Later retrieval and attribution.

D-C demonstrated that a wrong first-person paraphrase can propagate into subsequent responses even when memory storage remains correct.

Address the first spoken interpretation rather than only repairing later turns.

Improve:

- Speaker ownership.
- Preference attribution.
- Shared creative authorship.
- Current corrections.
- Temporal distinctions.
- Retrieved evidence interpretation.
- Missing-evidence awareness.
- Distinction between fictional and real experiences.
- Cross-session continuity.
- Uncertainty calibration.

When a paired exchange is missing from the available evidence, Akane should not invent its contents.

Investigate whether legitimate retrieval or context improvements can recover relevant paired evidence without materially increasing memory overhead.

Do not increase context size merely to hide retrieval limitations.

Do not treat model-generated assertions as verified memory facts.

Do not claim memory was saved or retrieved unless supported by trusted state.

Preserve existing memory correction, supersession, persistence and authorization protections.

Keep L3 as the existing memory subsystem rather than introducing a third independently loaded LLM.

## 12. Workstream E5 — L1 reasoning and factual judgment

Improve Gemma's direct reasoning reliability without unnecessarily delegating ordinary questions.

Investigate:

- Arithmetic.
- Percentages and fractions.
- Basic logic.
- Programming questions.
- Factual uncertainty.
- Contradictory statements.
- Unsupported assumptions.
- Contextual inference.
- Distinguishing evidence from speculation.

D-C achieved 18/20 technical controls compared with 17/20 for D-B, but repeatedly answered two-thirds of 81 incorrectly.

Investigate whether this reflects broader conditioning or reasoning weaknesses.

Use matched controls and independent seeds.

Do not hardcode specific calculations or answers.

Do not optimize only for the previously failed arithmetic examples.

Do not delegate every technical question to L2.

Gemma should retain responsibility for straightforward direct reasoning.

Improve its judgment about when a question requires additional background reasoning.

Distinguish legitimate model uncertainty from unnecessary refusal.

Improve honesty without making Akane excessively cautious or conversationally rigid.

## 13. Workstream E6 — L2 background reasoning intelligence

Evaluate and improve the existing Qwen 3.5 9B background reasoning mechanism.

Do not replace Qwen or introduce another model.

Investigate the actual background reasoning pipeline:

- Task interpretation.
- User intent preservation.
- Relevant context transfer.
- Reasoning instructions.
- Native reasoning generation.
- Reasoning budget.
- Termination behavior.
- Finding construction.
- Validation.
- Delivery to L1.

Improve Qwen's ability to:

- Understand the actual requested task.
- Identify relevant constraints.
- Ignore irrelevant context.
- Perform multi-step reasoning.
- Compare alternatives.
- Maintain numerical consistency.
- Recognize incomplete information.
- Correct intermediate reasoning mistakes.
- Distinguish facts from assumptions.
- Produce concise, useful findings.
- Preserve important qualifications.

Use diverse reasoning tasks rather than repeatedly evaluating only the printer comparison.

Include:

- Multi-step calculations.
- Budget comparisons.
- Constraint satisfaction.
- Scheduling and planning.
- Logical reasoning.
- Technical debugging.
- Code analysis.
- Conflicting evidence.
- Ambiguous requests.
- Tasks requiring explicit uncertainty.
- Tasks where no valid conclusion is possible.

Evaluate the actual native Qwen implementation.

Do not substitute mocked findings for reasoning qualification.

Do not require Qwen to generate unnecessarily long reasoning.

Investigate adaptive reasoning budgets where supported by actual model behavior and existing runtime constraints.

The model should use sufficient reasoning for the task without wasting tokens on unnecessary elaboration.

Do not implement hardcoded semantic task categories to determine reasoning depth.

Preserve existing timeout, cancellation, validation and failure protections.

## 14. Workstream E7 — L1 and L2 intelligence coordination

Improve how Akane uses background reasoning while remaining conversationally natural.

L1 should:

- Recognize when background reasoning is appropriate.
- Preserve the user's actual intent.
- Provide natural acknowledgments.
- Continue ordinary conversation while background work is pending when runtime policy permits.
- Avoid unnecessary process narration.
- Interpret completed findings correctly.
- Communicate important conclusions naturally.
- Preserve numerical values and material qualifications.
- Avoid claiming unfinished work is complete.
- Handle failed or cancelled tasks honestly.
- Answer follow-up questions using validated findings.

L2 should provide useful reasoning findings rather than character dialogue.

L1 should retain responsibility for public conversational expression.

Do not make L2 findings overwrite Akane's personality or conversational context.

Do not weaken exact finding preservation merely to make the response sound more natural.

Where the existing protected delivery path is intentionally plain, preserve its correctness while investigating safe improvements.

Do not introduce unsupported actions or fabricate external capabilities.

## 15. Adaptive intelligence requirements

The combined intelligence system should support:

- Adaptive context.
- Adaptive prompting.
- Adaptive response generation.
- Adaptive conversational depth.
- Adaptive character expression.
- Adaptive reasoning effort where qualified.
- Adaptive use of background findings.

Adaptive intelligence must remain model-driven.

Do not create a separate intelligence layer that makes semantic decisions on behalf of Gemma or Qwen.

Host-side infrastructure may manage:

- Trusted state.
- Context budgets.
- Native sampler configuration.
- Cache state.
- Execution authority.
- Resource limits.
- Validated result transport.
- Deterministic operational contracts.

Do not implement hardcoded conversational intelligence under the label of adaptive infrastructure.

Demonstrate meaningful improvements using actual native evaluations.

## 16. Development and experimentation strategy

Use mechanism-specific development and qualification.

1. Recover the D-C production baseline.
2. Establish matched intelligence evaluation panels.
3. Identify specific failure mechanisms.
4. Develop focused experimental candidates.
5. Qualify independently beneficial mechanisms.
6. Adopt qualified production improvements.
7. Evaluate interactions between adopted mechanisms.
8. Perform final integrated intelligence qualification.

Do not require every candidate to improve every intelligence dimension simultaneously.

Do not discard qualified improvements merely because an unrelated experiment fails.

Avoid repeated broad prompt rewrites without a specific hypothesis.

Avoid excessive experimentation with nearly identical static instructions.

Investigate native conditioning and model behavior directly.

Allow reasonable architectural refinement when supported by evidence.

Do not introduce unnecessary complexity.

Do not stop at documentation or experimental patches if production adoption is justified.

## 17. L1 conversational evaluation

Use the actual production application and native Gemma model.

Evaluate standalone conversation and sustained conversation separately.

Include:

- Casual conversation.
- Boredom.
- Humor and banter.
- Creative collaboration.
- Independent opinions.
- Disagreement.
- Quiet companionship.
- Emotional transitions.
- Topic changes.
- Natural endings.
- Memory ownership.
- Cross-session continuity.
- Technical reasoning.
- Capability awareness.
- Background task transitions.

Use longer trajectories than the four-turn D-C conversations where practical.

Include synthetic multi-session evaluations that preserve actual generated history.

Do not claim real multi-day endurance unless it was actually exercised over that duration.

Use independent profiles and verify actual native seed binding.

Keep at least 30% of final evaluation scenarios fresh relative to development.

Use masked or shuffled comparisons where practical.

Seek independent human judgments if available, but do not invent them or block the entire phase when they are unavailable.

Document reviewer limitations.

## 18. Conversational quality targets

Use D-C's fresh supplemental standalone panel as a historical reference.

| Dimension | D-C reference | E aspirational target |
|---|---:|---:|
| Naturalness | 6.13 | 7.8 |
| Character expression | 5.75 | 8.0 |
| Personality | 5.88 | 8.0 |
| Spontaneity | 6.00 | 7.8 |
| Social responsiveness | 6.13 | 8.0 |
| Response calibration | 5.63 | 8.0 |
| Spoken phrasing | 6.38 | 8.0 |
| Humor | 5.50 | 7.8 |
| Independent opinions | 5.50 | 8.0 |
| Initiative | 6.00 | 8.0 |

The D-C supplemental humor and opinion scores each came from two cases. Initiative came from one case.

Do not treat those small samples as stable population estimates.

Establish matched baselines for new evaluation panels.

Additional aspirational targets:

- Overall standalone conversation: 7.5–8.0/10.
- Sustained conversation: 7.5–8.0/10.
- Conversational continuity: 8.0/10.
- Context interpretation: 8.5/10.
- Grounding and honesty: 9.0/10.
- Technical competence: 8.5/10.

These are development aspirations, not mandatory universal acceptance thresholds or predicted results.

A meaningful, reproducible improvement below these targets may qualify.

Do not force experimental adoption merely to reach numerical targets.

## 19. L2 reasoning evaluation

Establish a new matched L2 reasoning baseline.

Do not assign an assumed current L2 accuracy score.

Measure:

- Task interpretation accuracy.
- Final answer correctness.
- Constraint satisfaction.
- Numerical consistency.
- Finding completeness.
- Unsupported assumptions.
- Uncertainty calibration.
- Reasoning termination.
- Validated delivery.
- Execution time.
- Generated reasoning positions.
- Finding positions.
- Timeout and cancellation behavior.

Use objective answers where available.

Use clearly defined rubrics for open-ended tasks.

Evaluate multiple task difficulties and independent seeds.

Report exact counts and denominators.

Distinguish:

- Incorrect reasoning.
- Correct reasoning with incorrect final findings.
- Correct findings with incorrect L1 synthesis.
- Timeout or incomplete reasoning.
- Validation failure.
- Delivery failure.

Aim for meaningful improvements over the matched baseline.

Do not claim general reasoning accuracy from a small set of synthetic tasks.

## 20. Runtime and resource requirements

Preserve local operation on the Apple M3 Pro with 18 GB unified memory.

Retain:

- Gemma 4 E4B IT.
- Qwen 3.5 9B.
- Existing qualified GGUF profiles.
- Gemma's 4,096-position context.
- Existing qualified Qwen context.
- Metal acceleration.
- Lazy embedding.
- Last-row output optimization.
- Concurrency and admission controls.
- Idle unloading.
- Existing memory scalability mechanisms.
- Kokoro TTS.
- Voice-priority delivery.
- Word-by-word text streaming.

D-C runtime references:

- Warm standalone first public text: 1.021 seconds.
- Warm follow-up first public text: 0.472 seconds.
- Warm standalone completion: 1.949 seconds.
- Follow-up completion: 1.359 seconds.
- Standalone P95 completion: 2.791 seconds.
- Raw decode: approximately 29–30 tokens per second.

Preserve the responsiveness benefits established by D-C.

These are reference measurements, not absolute experimental limits.

Allow justified intelligence-related tradeoffs.

Do not reopen broad Qwen memory optimization, graph optimization or speech runtime projects unless a demonstrated intelligence integration blocker requires it.

Measure cold and warm behavior separately.

Do not claim physical memory savings from reservation estimates or system-wide samples alone.

## 21. Acceptance criteria

Use flexible, mechanism-specific qualification.

Hard release blockers include:

- Unauthorized execution.
- Material privacy violations.
- Exposure of hidden reasoning or control text.
- Material memory corruption.
- Significant new unsupported execution claims.
- Material validated-finding corruption.
- Unsafe native state handling.
- Material routing regressions.
- Material runtime instability.
- Broken persistence or speech contracts.

Distinguish existing production limitations from newly introduced regressions.

Do not require a candidate to solve unrelated existing failures before qualifying.

Allow reasonable variation in:

- Subjective quality dimensions.
- Response length.
- Token consumption.
- Repeat-seed results.
- Modest latency changes.
- Implementation details.

Do not reject an entire architecture because of one isolated subjective loss.

Investigate whether regressions are systematic and materially attributable to the candidate.

Do not describe narrow routing or memory improvements as comprehensive conversational intelligence improvements.

Require actual native evidence.

## 22. Protected regression qualification

Use the established D-C verification process.

Reference inventory:

- 413 tracked tests.
- 1,159 maintained tests.
- CLI suites covering 147 and 801 tests.
- Both frontend suites covering 20 tests each.
- Nine guarded deferred cases.
- 54 focused checks.
- Four speech and public transport checks.
- 43 deadline, cancellation and failure checks.

Verify the current inventory.

Preserve the established maintained export overlay.

Do not weaken tests or silently exclude failures.

Run actual native Gemma and Qwen evaluations.

Verify:

- Explicit background delegation.
- Authorization.
- Validated finding correctness.
- Finding delivery and consumption.
- Persistence and reopen behavior.
- Cancellation.
- Deadline handling.
- Failure recovery.
- Existing memory protections.
- Kokoro integration.
- Exact spoken transcript behavior.

Run qualified concurrency checks when relevant to adopted changes.

Do not claim simultaneous native inference qualification from sequential tests.

## 23. Production implementation

Adopt independently qualified improvements into the actual production application.

Use focused, recoverable commits.

Document:

- What changed.
- Why it changed.
- Which intelligence limitation it addresses.
- Native evaluation evidence.
- Architectural implications.
- Runtime tradeoffs.
- Regression results.
- Rollback instructions.

Keep experimental candidates isolated until qualified.

Remove obsolete mechanisms where replacement is justified.

Do not leave unnecessary duplicate production implementations.

If a particular workstream cannot qualify, preserve production and report the limitation.

Continue other independent workstreams where feasible.

## 24. Final deliverables

Create:

`docs/STEP7S7E_CONVERSATIONAL_INTELLIGENCE_HANDOFF.md`

Update:

- `docs/STEP7S7E_RESTART.md`
- `docs/step7s7e/ORIGINAL_REQUEST.md`
- `docs/step7s7e/IMPLEMENTATION_PLAN.md`
- `docs/step7s7e/PROGRESS.md`
- `docs/step7s7e/DECISIONS.md`
- `docs/step7s7e/VERIFICATION.md`
- `docs/step7s7e/results.json`

Include native transcripts, evaluation stimuli, scoring rubrics, experimental artifacts, regression logs, runtime measurements and reproduction commands.

The final handoff must answer:

1. How did L1 conversational intelligence improve?
2. How did Akane's personality and character expression improve?
3. What adaptive intelligence mechanisms changed?
4. Did improvements generalize across independent seeds?
5. Did sustained conversation improve?
6. Did conversational initiative and humor improve?
7. Did emotional judgment improve?
8. Did unsupported assertions decrease?
9. Did memory ownership and continuity improve?
10. Did L1 technical reasoning improve?
11. How did L2 background reasoning improve?
12. Did L1 and L2 coordination improve?
13. Did validated finding synthesis improve?
14. Were L3 protections preserved?
15. Were D-C architectural benefits preserved?
16. What production changes were adopted?
17. What experiments were rejected?
18. What runtime tradeoffs were measured?
19. What limitations remain?
20. What should 7S7F qualify?
21. How can the changes be rolled back?

Clearly distinguish measured results, subjective ratings, hypotheses and aspirational targets.

## 25. Completion status

Use one of:

- PASS
- PASS WITH LIMITATIONS
- ISSUES
- IN PROGRESS

PASS requires meaningful, qualified production intelligence improvements across the primary phase objectives.

PASS WITH LIMITATIONS is appropriate when substantial improvements qualify but important limitations remain.

ISSUES applies when the primary intelligence objectives cannot be qualified.

IN PROGRESS applies when substantive implementation or verification remains incomplete.

Do not declare success based only on regression passes, documentation or isolated experimental gains.

Do not proceed automatically to 7S7F.

The final objective is a more natural, distinctive, grounded and intelligent Akane, with stronger direct conversational intelligence and more capable background reasoning.

Begin by creating the restart documentation, recovering the qualified D-C production state and establishing the intelligence evaluation baseline. Continue through implementation, qualification and production adoption.