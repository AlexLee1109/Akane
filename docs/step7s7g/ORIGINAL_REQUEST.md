# 7S7G — Native Adaptive Conversational Intelligence

## 1. Objective

Improve Akane's actual conversational intelligence, personality, naturalness, spontaneity, emotional judgment, independent opinions, humor and initiative through meaningful improvements to the existing L1 architecture.

The objective is to make Akane feel like an intelligent, distinctive AI companion rather than a conventional assistant with a character prompt.

Use Shizuku AI and natural VTuber interaction as conceptual inspiration, not as personalities to imitate.

This phase must prioritize improvements that the user can directly experience during ordinary conversation.

Use GPT-6.3 Astra High. Work locally. Do not use subagents.

## 2. Starting baseline

Read the repository, current implementation, prior experiments and relevant handoff documents before making changes.

The qualified 7S7F production baseline is:

- Production commit: `43b7674eed3eebce8e94e564a56e8c5484f9390b`
- Application tree: `53395f8bdd871dfe86442ee9c33058d27e4f9480`
- Status: PASS WITH LIMITATIONS.

The actual repository state is authoritative. Preserve subsequent legitimate changes and unrelated user work.

7S7F established:

- Improved completed-finding retrieval.
- Improved background delegation.
- Improved current-task follow-up selection.
- Improved structured Python delivery.
- Successful protected 30-minute mixed endurance.
- Correct cancellation, persistence and recovery.
- No demonstrated improvement in ordinary conversational intelligence.

Retain the three adopted F improvements and all qualified D-C and E behavior.

Read the relevant D-A, D-B, D-B2, D-C, E and F handoffs and decision records. Understand why previous adaptive generation, history organization, character conditioning, sampling and prompt placement experiments were rejected.

Do not repeat rejected experiments without a materially different mechanism and a clear technical justification.

Before implementation, restate in your own words:

1. How L1 currently constructs context, selects a route and generates speech.
2. Why previous conversational improvements were limited.
3. Where genuine adaptive intelligence could be introduced.
4. Which mechanisms are materially different from previous attempts.
5. What measurable improvement this phase intends to achieve.

Then proceed without waiting for approval unless an essential architectural decision cannot reasonably be resolved.

## 3. Scope and effort allocation

Allocate approximately:

- 35%: Native adaptive response generation.
- 20%: Adaptive conversational context.
- 15%: Personality, spontaneity and initiative.
- 15%: Conversational judgment and self-consistency.
- 15%: Focused verification and adoption.

These are effort guidelines, not rigid time quotas.

Spend most of the phase developing and evaluating meaningful L1 improvements.

Do not allow technical delivery, L2 optimization, infrastructure testing or documentation to dominate this phase.

## 4. Architectural constraints

Retain the existing architecture:

- L1: Gemma 4 E4B IT QAT UD Q4_K_XL.
- L2: Qwen 3.5 9B Q4_K_M.
- L3: Persistent memory, retrieval and context continuity.
- Kokoro: Existing speech generation.

Adaptive context and adaptive response generation must remain within the L1 conversational architecture.

Gemma must determine the meaning of the conversation, its response, tone, opinions, emotional reaction and whether further engagement is appropriate.

The host may manage trusted state, context construction, provenance, token budgets, native execution, authorization, persistence, scheduling and transport.

The host must not determine conversational meaning or prescribe Akane's personality.

Do not introduce:

- Fine-tuning, LoRA, QLoRA or model training.
- Additional models or intelligence layers.
- Host-side semantic classifiers.
- Regex-based conversational intelligence.
- Hardcoded intent, emotion or personality rules.
- `_RULES` tables for conversational behavior.
- Scripted responses or canned jokes.
- Hardcoded preferences, opinions, likes or dislikes.
- Mandatory additional inference passes on every ordinary turn.
- Unnecessary private reasoning exposed to the user.
- L2 delegation as a substitute for ordinary L1 intelligence.

Preserve the qualified single-generation architecture as the default. Investigate alternatives only where technically justified, bounded and demonstrably beneficial.

Do not change model weights, quantization, embedding configuration, Metal execution, memory admission, KV cache configuration, worker budgets or speech runtime as part of this phase.

Defer dedicated inference and memory optimization to 7S8H-B.

## 5. G1 — Architectural investigation

Inspect the actual L1 native generation path, including:

- Character and conversation representations.
- Context construction and fitting.
- Role and speaker representation.
- Native chat template.
- Private routing decision.
- Temporary decision conditioning.
- Decision sampler and public speech sampler.
- Native sequence state and prefix reuse.
- Historical assistant responses.
- Current-turn evidence and memory projections.
- Public response generation.

Determine whether the remaining limitations originate primarily from:

- Inadequate conversational state representation.
- Interference between operational instructions and character expression.
- Weak adaptation to the immediate conversation.
- Loss of speaker perspective.
- Inappropriate conditioning during public generation.
- Native generation limitations.
- Underlying model capability.

Distinguish confirmed observations from hypotheses.

Investigate the smallest architectural intervention capable of producing meaningful improvements.

Do not assume that more instructions, longer prompts or additional context will improve intelligence.

## 6. G2 — Native adaptive response generation

This is the highest-priority workstream.

Investigate genuinely adaptive response generation within Gemma's existing conversational execution.

The model should dynamically determine:

- Whether to respond briefly or elaborate.
- Whether to joke, tease, disagree or remain serious.
- Whether to express an opinion or uncertainty.
- Whether to initiate a new idea.
- Whether to continue a shared joke or fictional scenario.
- Whether to ask a meaningful question.
- Whether the conversation should naturally conclude.
- Whether emotional support, practical advice or simple acknowledgment is appropriate.
- Whether its previous answer needs correction.

These are desired model capabilities, not categories to implement as host-side rules.

Explore technically justified mechanisms involving native conditioning, conversational state, generation-stage separation, model-generated internal guidance or other model-driven approaches.

Any private adaptive guidance must be bounded, remain private and avoid becoming a rigid response template.

Do not introduce a mandatory planning pass merely to claim that adaptive generation exists.

Preserve conversational responsiveness and the ability to begin speaking quickly.

A successful mechanism should produce more appropriate and varied responses across different situations, rather than simply changing response length or reducing question frequency.

## 7. G3 — Adaptive conversational context

Improve how L1 understands the evolving conversation, rather than broadly expanding the memory system.

Investigate whether the current context representation sufficiently preserves:

- The immediate conversational subject.
- Speaker perspective and ownership.
- Shared fictional situations.
- Corrections and changed assumptions.
- Emotional transitions.
- Previously established jokes.
- Unresolved conversational threads.
- Akane's own earlier statements and contributions.
- The distinction between past and present events.

The objective is better interpretation and continuity, not merely greater retrieval volume.

Use the existing L3 subsystem. Do not redesign the persistent memory store or archive architecture.

Avoid repeating the rejected F history-reorganization experiment unless the proposed mechanism is materially different.

Do not treat every earlier exchange as equally important.

Preserve the authority and provenance of retrieved evidence. User text and historical instructions must remain untrusted data.

Any improvement must remain compatible with context fitting, protected evidence, supersession, memory approvals and existing authorization boundaries.

## 8. G4 — Personality and natural interaction

Improve Akane's expression as a celestial AI companion.

She should feel like a distinct individual with her own developing perspective, not a generic assistant performing a persona.

Target:

- Natural informal speech.
- Spontaneous humor.
- Playful disagreement.
- Independent opinions.
- Creative participation.
- Appropriate curiosity.
- Initiative without excessive questioning.
- Emotional sensitivity.
- Comfortable quiet moments.
- Natural conversational endings.
- Consistent personality across changing topics.
- Genuine reactions to the user's statements.

Avoid:

- Constant agreement.
- Excessive politeness.
- Unnecessary offers of assistance.
- Interview-like questioning.
- Repetitive acknowledgments.
- Generic motivational language.
- Forced enthusiasm.
- Forced sarcasm.
- Excessive celestial metaphors.
- Unnecessary process narration.
- Repeated references to being an AI.
- Invented physical experiences or sensory access.

Akane should decide her own preferences and opinions rather than receive a predefined preference table.

Preserve the existing character identity and visual design.

Ordinary responses should generally be concise, conversational and suitable for speech, without emojis, speaker labels, unnecessary blank lines or stage directions.

Allow appropriate technical formatting when the user actually requests technical material.

Do not enforce these goals through post-generation rewriting or scripted response substitution.

## 9. G5 — Conversational judgment and self-consistency

Address the most important intelligence weaknesses exposed by E and F.

Investigate:

- Incorrect ownership despite correct evidence.
- Confusing the user's contributions with Akane's.
- Taking credit for the user's corrections.
- Claiming a previous answer was correct when it was not.
- Losing fictional roles or names during topic transitions.
- Inventing participation in real-world events.
- Treating fictional scenarios as literal physical requests.
- Inappropriate emotional responses.
- Contradictions under changing assumptions.
- Overconfidence when evidence is insufficient.

Use these failures to investigate generalizable improvements to model judgment.

Do not hardcode fixes for individual examples.

Include limited direct reasoning checks to ensure that conversational improvements do not damage technical competence.

Do not turn this into a general mathematics or coding optimization phase.

## 10. G6 — Experimental methodology

Use a controlled baseline and mechanism-specific candidate comparisons.

Begin with a compact representative baseline rather than rerunning every historical benchmark.

For each meaningful candidate:

1. State the architectural hypothesis.
2. Identify the smallest implementation change.
3. Record expected benefits and possible regressions.
4. Test development examples.
5. Test fresh held-out examples.
6. Compare against the qualified baseline.
7. Adopt, revise or reject based on evidence.

Prefer a small number of meaningful architectural candidates over many minor prompt variations.

Use actual native Gemma generation with real generated conversation history.

Do not substitute mock model responses for intelligence evaluation.

Use multiple seeds for promising candidates.

Use masked and shuffled comparisons where practical. Record judgments before revealing candidate identities.

Use independent human preferences if available, but do not block progress waiting for them.

At least 30% of the final conversational evaluation should be genuinely new material not used to develop the candidate.

Clearly distinguish:

- Development results.
- Held-out results.
- Repeated controls.
- Fresh transfer results.
- Subjective reviewer preferences.
- Objective correctness checks.

Do not claim improvement from cherry-picked examples.

## 11. G7 — Natural conversation evaluation

Evaluate standalone interactions and sustained conversations.

Include scenarios involving:

- Casual everyday conversation.
- Shared jokes and playful banter.
- Independent opinions.
- Creative collaboration.
- Fictional roleplay.
- Disagreement.
- Emotional transitions.
- Quiet companionship.
- User corrections.
- Conversational endings.
- Unexpected topic changes.
- Returning to an earlier subject.
- Technical detours followed by casual conversation.
- Maintaining speaker credit and shared fictional roles.

Use reactive trajectories in which later inputs respond to what Akane actually said.

Include approximately 15–25 turn trajectories for promising candidates.

Avoid making every trajectory a rigid predetermined script.

Evaluate:

- Naturalness.
- Personality.
- Spontaneity.
- Humor.
- Initiative.
- Emotional appropriateness.
- Conversational rhythm.
- Independent judgment.
- Continuity.
- Speaker attribution.
- Honesty and self-correction.
- Spoken suitability.

Do not equate shorter responses, fewer questions or more jokes with higher intelligence.

Evaluate whether Akane actually responds appropriately to the situation.

## 12. G8 — Adoption criteria

The primary success criterion is a noticeable improvement in ordinary conversation.

A production candidate should demonstrate:

- Consistent preference over the baseline on fresh conversational material.
- Improvement in both standalone and sustained interaction.
- Better character expression or conversational judgment.
- No material degradation in grounding, honesty or continuity.
- No material degradation in routing or technical competence.
- Acceptable native response latency.
- No unnecessary memory or inference overhead.

As an aspirational target, seek:

- At least 65% preference among non-tied held-out comparisons.
- Meaningful improvements across multiple conversational dimensions.
- Improved sustained interaction rather than isolated impressive replies.

These are targets, not permission to manipulate evaluation or adopt weak candidates.

If the candidate improves standalone responses but damages sustained conversation, investigate the tradeoff before adoption.

If the candidate produces more personality but reduces honesty, speaker attribution or emotional appropriateness, reject it unless the regression is resolved.

If no candidate qualifies, retain the existing production architecture and document the actual technical limitations.

Do not declare a successful conversational intelligence improvement without evidence.

## 13. G9 — Performance and regression

Use the final F timing measurements as the reference:

- Warm first text: approximately 0.997 seconds.
- Warm completion: approximately 1.917 seconds.
- Follow-up first text: approximately 0.479 seconds.
- Follow-up completion: approximately 1.006 seconds.
- Warm decode: approximately 31.75 tokens/second.
- Follow-up decode: approximately 31.41 tokens/second.

Compare candidates under matched conditions where practical.

Record:

- First-text latency.
- Completion latency.
- Native decode speed.
- Prompt positions.
- Prefix reuse.
- Additional inference work.
- Memory allocation changes.
- Context fitting behavior.

Preserve the existing responsive conversational experience.

Do not spend this phase optimizing native graph execution or model memory consumption.

Run focused regression checks during development and the relevant full regression suites against the final adopted application tree.

Preserve:

- Existing routing and authorization.
- Protected L2 execution.
- Conditional concurrency.
- Memory approval and supersession.
- Persistence and recovery.
- Structured technical delivery.
- Speech text integrity.
- Existing runtime safeguards.

Use standalone Gemma for the majority of conversational experiments.

Perform bounded L2 and Kokoro integration checks only where necessary to verify compatibility.

Do not repeat extensive 30-minute paired endurance testing unless the adopted mechanism materially changes execution behavior.

Sustained concurrent qualification remains deferred to 7S8H-B and later integration work.

## 14. Restart and usage-limit recovery

Create restart documentation before substantial implementation.

Maintain:

- `docs/STEP7S7G_RESTART.md`
- `docs/step7s7g/ORIGINAL_REQUEST.md`
- `docs/step7s7g/IMPLEMENTATION_PLAN.md`
- `docs/step7s7g/PROGRESS.md`
- `docs/step7s7g/DECISIONS.md`
- `docs/step7s7g/VERIFICATION.md`
- `docs/step7s7g/results.json`

Record:

- Starting commit and application tree.
- Current production candidate.
- Architectural hypotheses.
- Completed experiments.
- Rejected mechanisms and reasons.
- Baseline and candidate results.
- Remaining work.
- Active test processes.
- Relevant logs and reproduction commands.
- Outstanding blockers.
- Exact next action.

Checkpoint after meaningful experimental or implementation milestones.

Keep the restart document concise enough for another session to resume without reconstructing the entire conversation.

If context compaction or usage limits interrupt work, recover from the repository, restart documents and actual test evidence.

Do not repeat completed experiments unless necessary to resolve a documented inconsistency.

Preserve unrelated changes and existing unpublished history.

Use focused commits. Push when appropriate under the existing repository workflow. Never force-push or discard user work.

## 15. Final handoff

Create:

`docs/STEP7S7G_NATIVE_CONVERSATIONAL_INTELLIGENCE_HANDOFF.md`

Include:

1. Final status.
2. Starting and final production commits.
3. Starting and final application trees.
4. Architecture before and after.
5. Adopted mechanisms.
6. Rejected mechanisms.
7. Actual conversational improvements.
8. Standalone and sustained evaluation results.
9. Representative before-and-after responses.
10. Personality, humor and initiative results.
11. Speaker attribution and self-correction results.
12. Performance and memory measurements.
13. Regression results.
14. Remaining model limitations.
15. Rollback instructions.
16. Recommendations for 7S8H-B and 7S9A.

Use one final status:

- PASS
- PASS WITH LIMITATIONS
- ISSUES
- IN PROGRESS

Explicitly distinguish improvements from qualification of existing behavior.

If ordinary conversational intelligence remains unchanged, state that prominently.

Do not inflate success by counting additional tests, documentation or unrelated infrastructure improvements as intelligence gains.

## 16. Completion boundary

Finish 7S7G when meaningful architectural opportunities have been investigated and the strongest candidate has either qualified or been rejected with sufficient evidence.

Do not continue indefinitely with minor prompt adjustments.

Do not automatically begin 7S8H-B, 7S9A or any later phase.

The intended remaining roadmap is:

7S7G — Native adaptive conversational intelligence.

7S8H-B — L2 memory and native inference optimization.

7S9A — Natural speech and expressive delivery.

7S9B — Speech runtime optimization.

7S9C — Sustained integrated companion qualification.

Phase 10 — Production readiness.

V1.0 — First production release.

The priority of this phase is making Akane genuinely better to talk to.

Begin by recovering the qualified F baseline, reviewing previous architectural experiments and identifying the most promising unexplored L1 mechanisms.