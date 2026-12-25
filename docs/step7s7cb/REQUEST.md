# 7S7C-B — Adaptive Conversational Architecture and Natural Intelligence

## 0. Execution requirements and usage-aware continuation

Execute this phase as a single engineering session at the currently selected reasoning effort.

- Do not use subagents or child sessions.
- Do not push to GitHub.
- Preserve unrelated working-tree changes.
- Inspect the actual current repository before making assumptions.
- Use existing Akane engineering, architecture, debugging and verification skills where applicable.
- Make focused, independently verifiable commits.
- Do not repeat unsuccessful experiments without a new causal hypothesis.
- Do not weaken verification requirements to obtain a passing result.
- Do not proceed automatically into subsequent phases.

This is an architectural investigation and implementation phase, not another general character prompt optimization exercise.

### 0.1 Usage constraints

The current session is starting with approximately 20% of the five-hour usage allowance remaining. The allowance will reset later, and this phase may need to continue in a new session.

Do not assume the entire phase can be completed within the remaining allowance.

Prioritize:

1. Repository and evidence reconciliation.
2. Architectural investigation.
3. Regression diagnosis and recovery.
4. Concrete adaptive intelligence implementation planning.
5. Independently scoped implementation.
6. Native experiments and comprehensive qualification.

Do not rush implementation, prematurely adopt experimental changes or reduce verification quality to finish within the remaining allowance.

### 0.2 Mandatory persistent resume documentation

Create these documents early:

- `docs/STEP7S7CB_RESTART.md`
- `docs/step7s7cb/PROGRESS.md`
- `docs/step7s7cb/IMPLEMENTATION_PLAN.md`
- `docs/step7s7cb/ARCHITECTURE_AND_FAILURE_ANALYSIS.md`
- `docs/step7s7cb/VERIFICATION.md`

Treat `STEP7S7CB_RESTART.md` as a continuously maintained, self-contained resume document.

Do not wait until the end of the session to create or update it.

The restart document must contain:

- Original objectives and constraints.
- Starting repository commit and application tree.
- Current commit and working-tree status.
- Unrelated changes that must be preserved.
- Relevant previous handoffs and evidence.
- Completed investigations.
- Confirmed findings and unresolved hypotheses.
- Regression failures and diagnoses.
- Adaptive mechanisms investigated.
- Actual implementation changes and affected code paths.
- Experimental configurations and parameters.
- Completed verification results.
- Rejected approaches and reasons.
- Remaining implementation tasks in priority order.
- Remaining verification requirements.
- Exact reproduction commands.
- Exact continuation commands.
- Temporary exports, fixtures, logs and evidence needed for continuation.
- Rollback instructions.
- The next concrete engineering action.

Clearly distinguish:

- Completed and verified.
- Implemented but not fully verified.
- Investigated but not implemented.
- Rejected.
- Not started.
- Blocked.

After each independently meaningful work unit:

1. Save relevant evidence.
2. Update the progress ledger.
3. Update the restart document.
4. Record the exact next action.
5. Commit coherent phase-owned changes when appropriate.

Do not rely on conversation history, context compaction or session memory to preserve engineering decisions.

Keep experimental application changes isolated until qualified.

### 0.3 Usage exhaustion

If execution must stop before completion:

- Preserve completed work and evidence.
- Leave the repository in a recoverable state.
- Report the phase as IN PROGRESS.
- Do not issue a final PASS or ISSUES verdict solely because usage was exhausted.
- Identify the exact next engineering action.
- Ensure another session can continue without repeating completed work.

Because remaining usage may not be directly observable, maintain restart readiness throughout execution.

## 1. Primary objectives

Investigate, implement and qualify meaningful improvements to:

1. Adaptive context.
2. Adaptive prompting within L1.
3. Model-native adaptive response generation.
4. Direct natural conversational intelligence.
5. Conversational context interpretation.
6. Interaction between routing and public conversational generation.
7. Existing application regression recovery.

The primary objective is to make Akane feel substantially more like a natural, expressive, independent virtual companion rather than a conventional AI assistant.

Use Shizuku AI and natural VTuber-style interactions as conceptual inspiration, without copying another character's identity or assuming architectural equivalence.

Akane must retain her own identity.

The target remains approximately 8/10 conversational quality across applicable evaluation dimensions.

Treat this as an aspirational engineering target, not a guaranteed result.

## 2. Reconcile previous evidence

Read relevant architecture documentation, production code and handoffs, including:

- 7S7A and 7S7B.
- 7S7C character intelligence.
- 7S7C-A adaptive conversation.
- 7S8F production runtime.
- 7S8G memory intelligence.
- 7S8H sustained runtime.
- Current character and conversation resources.
- Current speech implementation.
- Current regression evidence.

Specifically inspect:

- `docs/STEP7S7CA_ADAPTIVE_CONVERSATION_HANDOFF.md`
- `docs/STEP7S7CA_RESTART.md`
- `docs/step7s7ca/ARCHITECTURE_AND_FAILURE_ANALYSIS.md`
- `docs/step7s7ca/VERIFICATION.md`
- `docs/step7s7ca/results.json`
- Relevant native comparison ledgers and fixtures.

The 7S7C-A reference was `3d9c0c9`, with application tree `fba08f6181ce1fb5903813c8c6f31d978397c931`.

Verify the actual current state rather than assuming these identifiers remain current.

### 2.1 Historical positive evidence

The earlier 7S7C Grounded candidate demonstrated the following held-out improvements on a 0–4 scale:

| Dimension | Original | Grounded | Relative improvement |
|---|---:|---:|---:|
| Character fidelity | 2.60 | 3.00 | 15.4% |
| Personality | 2.65 | 2.90 | 9.4% |
| Initiative | 2.50 | 3.05 | 22.0% |
| Response calibration | 2.60 | 3.00 | 15.4% |
| Social judgment | 2.85 | 3.15 | 10.5% |
| Naturalness | 3.00 | 3.10 | 3.3% |

These results demonstrate that Gemma's conversational behavior is sensitive to supplied context and guidance.

However, Grounded was correctly rejected because of material reliability regressions.

Investigate whether the beneficial behaviors can be recovered through better context representation, instruction organization and model-native adaptation without reintroducing the regressions.

Do not simply restore Grounded.

### 2.2 Latest 7S7C-A evidence

The rejected candidate demonstrated the following directional improvements:

| Dimension | Production | Candidate |
|---|---:|---:|
| Naturalness | 5.625 | 5.938 |
| Character fidelity | 5.625 | 5.938 |
| Personality | 5.312 | 5.833 |
| Spontaneity | 4.271 | 5.208 |
| Humor and banter | 5.000 | 6.250 |
| Rhythm | 5.729 | 6.042 |
| Social responsiveness | 6.042 | 6.250 |
| Independent opinions | 5.833 | 6.667 |
| Initiative | 5.521 | 6.250 |
| Context understanding | 6.979 | 7.396 |

The candidate nevertheless failed because of:

- Eight wins, seven ties and nine losses on the primary held-out comparison.
- Declining multi-turn naturalness.
- Seed sensitivity.
- Unsupported action claims.
- Unnecessary delegation.
- Technical accuracy regressions.
- Missing requested details.
- Increased generated tokens and verbosity.
- Increased tail latency.
- Persistent speaker ownership failures.

The candidate sampled approximately 26% more positions on the fresh comparison. Median first public delta increased approximately 28%, and p95 completion increased approximately 37%.

Do not compare historical and current scores as though they were matched experiments.

Use these results to identify potentially recoverable behavioral improvements, not to justify adopting previously rejected candidates.

### 2.3 Important distinction

7S7C-A primarily investigated:

- Static instruction variants.
- Speaker guidance.
- Response calibration.
- Conversational voice.
- Fixed sampling changes.
- Limited examples.
- Context admission.
- Instruction placement.
- A history-dependent reminder.

These experiments do not establish that every viable adaptive conversational architecture has been exhausted.

Distinguish explicitly between:

1. Static prompt optimization.
2. Adaptive context composition.
3. Adaptive instruction composition.
4. Model-native adaptive response generation.
5. Direct conversational intelligence improvements.

Do not report one category as another.

## 3. Preserve Akane's architecture

Maintain the existing architecture:

- L1: Gemma 4 E4B interaction, conversational interpretation, judgment, public response and synthesis.
- L2: Qwen3.5-9B background reasoning.
- L3: Persistent memory, retrieval, approved history and continuity.
- Speech: Kokoro output subsystem.

Adaptive context, adaptive prompting and adaptive response generation must be integrated into the existing L1 interaction architecture.

Do not introduce a separate conversational intelligence model or independent adaptive prompting layer.

Preserve the current model artifacts, quantization, native runtime profiles and qualified memory policies unless a separately justified compatibility correction is necessary.

### 3.1 Prohibited approaches

- Fine-tuning, LoRA, QLoRA or model training.
- Replacing Gemma or Qwen.
- Additional mandatory inference passes.
- External conversational classifiers.
- Regex-based intent or emotion classification.
- Keyword-based personality switching.
- Hard-coded conversational modes.
- `_RULES`-style behavioral engines.
- Scripted conversational responses.
- Hard-coded likes, dislikes or opinions.
- Artificial affection or relationship scores.
- Mandatory use of L2 for ordinary conversation.
- Additional persistent conversational state without demonstrated necessity.
- STT, Live2D, vision or unrelated features.

Deterministic handling of trusted application state, message roles, memory eligibility, correction provenance and execution contracts remains permitted.

Do not confuse deterministic evidence handling with hard-coded conversational judgment.

## CB.1 — Regression recovery and trustworthy baseline

The unchanged 7S7C-A application produced:

- Tracked suite: 397 passes, seven failures and eight skips.
- Larger local suite: 1,130 passes, 19 failures, eight skips and one deselection.

Investigate every reported failure.

Distinguish:

- Actual production defects.
- Stale test assumptions following TTS integration.
- Timing-sensitive test behavior.
- Failed-turn projection problems.
- Instruction assertion incompatibilities.
- Context pressure failures.
- Import and environment issues.
- Unrelated local test modifications.

Where TTS changes the expected transport contract, update the implementation or test only after establishing the intended behavior.

Do not simply disable TTS globally to obtain a passing suite.

Explicit text-only configurations are permitted when a test genuinely targets text-only behavior, provided default speech-enabled behavior receives equivalent appropriate coverage.

Preserve:

- Voice priority.
- Word-by-word text streaming.
- Speech cancellation.
- Exact transcript reconstruction.
- Background execution guarantees.
- Event ordering and ownership.
- Failed-turn handling.
- Existing safety and integrity contracts.

Reproduce the failures before changing them.

Record root causes, changes, reproduction commands and verification.

Where feasible, isolate regression recovery commits from conversational architecture changes.

Establish a recovered baseline before comparative conversational evaluation.

If any existing failures remain unresolved, document their exact impact and do not claim a clean baseline.

## CB.2 — Comprehensive L1 architectural audit

Trace the actual interaction pipeline from user input to public text and speech.

Inspect:

- Request handling.
- Session history construction.
- Character identity resources.
- Conversation guidance.
- Structural instructions.
- Native chat template.
- System and message role representation.
- Context assembly.
- Context fitting and truncation.
- Retrieved memory representation.
- Speaker ownership.
- Correction and supersession representation.
- Routing and delegation.
- Private R/D generation.
- Public response generation.
- Acknowledgment generation.
- Finding synthesis.
- Sampling.
- Native stop behavior.
- Prefix caching and reuse.
- Marker filtering.
- Streaming.
- TTS integration.

Identify:

- Duplicated instructions.
- Conflicting instructions.
- Instructions unnecessarily present on ordinary conversational turns.
- Context representations that obscure speaker ownership.
- Routing requirements that may interfere with natural language.
- Structural overhead.
- Information lost during fitting.
- Evidence present but misinterpreted.
- Context that encourages assistant-like behavior.
- Differences between the intended architecture and actual implementation.

Do not assume that more instructions produce better results.

Do not assume that shorter instructions automatically produce better results.

Establish specific, testable causal hypotheses.

Produce a current architecture map and a proposed improvement map before substantial implementation.

## CB.3 — Genuine adaptive context composition

Investigate and implement a bounded adaptive context mechanism within L1.

Adaptive context should improve how relevant conversational information is selected, organized, attributed and supplied to Gemma.

It should not attempt to classify the user's personality, emotion or conversational intent through hard-coded rules.

Investigate:

### CB.3.1 Conversational evidence representation

Determine whether Gemma receives dialogue and retrieved evidence in the most effective native representation.

Compare justified alternatives involving:

- Native message roles.
- Speaker-attributed history.
- Approved memory provenance.
- Current versus historical information.
- User statements versus Akane statements.
- Current corrections versus superseded preferences.
- Background findings versus ordinary dialogue.
- Relevant continuity information.

Preserve original meaning and attribution.

Do not rewrite historical statements into invented summaries.

Do not allow retrieved content to become trusted system instructions.

### CB.3.2 Context relevance and fitting

Investigate whether the existing L1 fitting mechanism can preserve more useful conversational information without unnecessarily increasing prompt size.

Preserve:

- Current user message.
- Required execution instructions.
- Relevant recent dialogue.
- Corrections and supersession.
- Applicable approved evidence.
- Necessary speaker ownership.
- Validated background findings.

Avoid unconditional memory-first or history-first ordering.

7S7C-A demonstrated that prioritizing an older approval could evict a newer correction.

It also demonstrated that fitting both pieces of evidence did not necessarily correct Gemma's interpretation.

Address selection and interpretation as separate problems.

### CB.3.3 Context interpretation

Investigate whether clearer structural representation improves:

- Speaker attribution.
- Pronoun interpretation.
- Correction precedence.
- Reference resolution.
- Running jokes.
- Previously established opinions.
- Topic continuity.
- Distinguishing Akane's contributions from the user's.

Use the pottery glaze, recipe recall, crown/deputy and other historical failure cases as diagnostic fixtures.

Do not treat these fixtures as sufficient evidence of general improvement.

Add fresh structurally similar scenarios.

### CB.3.4 Implementation requirements

The adaptive context mechanism must:

- Operate within existing L1 context assembly.
- Avoid additional mandatory inference.
- Preserve L3 authority over approved memory and persistence.
- Preserve trusted instruction boundaries.
- Remain bounded by the existing context budget.
- Avoid unnecessary persistent state.
- Maintain acceptable prefix reuse and latency.
- Be independently testable.
- Have a clear rollback path.

Do not expand this into a general L3 storage redesign.

Broader memory intelligence remains within 7S7D.

## CB.4 — Genuine adaptive prompting within L1

Investigate and implement actual context-dependent instruction composition within the existing L1 architecture.

Do not merely replace one static conversation guide with another.

Distinguish:

- Permanent identity.
- Permanent truthfulness and capability boundaries.
- Permanent security and ownership requirements.
- Trusted execution-specific instructions.
- Context-dependent evidence.
- Model-native conversational judgment.

The permanent instructions should remain compact, coherent and stable where possible.

Trusted execution-specific guidance should be present when required by the actual application state.

Investigate whether ordinary conversation can avoid unnecessary instructions related to execution paths that are not active, without preventing Gemma from making valid routing decisions.

Do not remove required routing or safety instructions merely to improve conversational scores.

### CB.4.1 Adaptive behavior without classifiers

Do not introduce host-side conversational classification.

The application must not use keywords, regex, sentiment categories or predefined personality modes to decide whether Akane should be playful, serious, emotional or technical.

Gemma must interpret conversational meaning itself.

The host may adapt the supplied context and trusted execution instructions using information it already legitimately possesses.

Explicitly acknowledge the single-pass limitation:

The host cannot use Gemma's not-yet-generated semantic judgment to construct the same generation's prompt without an additional inference pass.

Do not disguise an extra inference pass as adaptive prompting.

### CB.4.2 Recover beneficial conversational guidance

Investigate the specific qualities associated with the earlier Grounded and 7S7C-A improvements:

- Character fidelity.
- Personality.
- Initiative.
- Social responsiveness.
- Response calibration.
- Spontaneity.
- Humor.
- Independent opinions.
- Natural rhythm.

Determine whether these qualities can be encouraged through better instruction responsibilities and contextual representation rather than a longer universal behavioral guide.

Do not conditionally select rejected prompts using a hard-coded conversational classifier.

### CB.4.3 Implementation and proof

Produce at least one concrete, testable adaptive instruction composition candidate unless architectural investigation establishes a specific technical blocker.

Document:

- Actual code paths.
- Inputs to composition.
- Which information remains invariant.
- Which information changes.
- Why it changes.
- Resulting rendered prompt differences.
- Token costs.
- Prefix reuse implications.
- Interaction with routing.
- Security and trust boundaries.

Demonstrate actual adaptation using representative runtime inputs.

Do not claim implementation solely because the prompt instructs Gemma to be adaptive.

If a genuine mechanism is infeasible under the architectural constraints, document the exact blocker and evidence.

## CB.5 — Model-native adaptive response generation

Improve Gemma's ability to determine an appropriate conversational response from the supplied context.

The desired adaptation includes:

- Tone.
- Length.
- Emotional responsiveness.
- Humor.
- Playfulness.
- Initiative.
- Directness.
- Curiosity.
- Conversational rhythm.
- Independent opinions.
- Technical precision.
- Natural closure.

These are evaluation dimensions, not predefined runtime modes.

Gemma should decide how to express herself based on conversational meaning.

Investigate whether improvements can be achieved through:

- Better context representation.
- Reduced instruction conflicts.
- Improved separation of instruction responsibilities.
- Better use of native dialogue structure.
- Improved public generation boundaries.
- Reduced structural interference.
- More coherent character grounding.

Preserve the existing single-pass interaction architecture.

Do not introduce a separate response planner, classifier, mandatory reflection call or second conversational model.

Do not claim that model-native adaptive response generation has been implemented merely because additional instructions describe desirable behavior.

Establish what materially changes in the actual generation conditions and verify whether that change improves adaptation.

## CB.6 — Routing and public generation interaction

7S7C-A confirmed that private R/D routing and public speech share one native generation and sampler.

Investigate whether this arrangement contributes to:

- Formal assistant-like wording.
- Repeated acknowledgments.
- Unnecessary delegation.
- Structural leakage.
- Public self-labeling.
- Excess explanation.
- Reduced spontaneity.
- Inconsistent public response calibration.

Trace the exact routing and generation contracts.

Investigate justified architectural improvements involving:

- Instruction placement.
- Native role representation.
- Structural boundaries.
- Route decision representation.
- Public response conditioning.
- Removal of unnecessary duplicated structural guidance.
- Existing generation and sampling interfaces.

Do not assume a particular solution is available.

Do not introduce additional mandatory model calls.

Do not implement an unsafe mid-generation sampler switch.

Do not replace model-native delegation judgment with keyword routing.

Preserve:

- Valid route decisions.
- Exact task authorization.
- Private reasoning confidentiality.
- Honest acknowledgments.
- Accurate finding synthesis.
- Cancellation.
- Background failure handling.
- No fabricated execution claims.
- Existing qualified concurrency and protected execution behavior.

Any routing contract change must receive dedicated regression and native qualification.

If routing isolation cannot be improved safely within the existing architecture, retain the existing implementation and document the blocker.

## CB.7 — Direct natural conversational intelligence

Natural conversation quality is an explicit implementation objective, not merely a secondary outcome of adaptive context.

Investigate and improve Akane's ability to engage in natural, expressive, contextually appropriate conversation.

### CB.7.1 Reduce assistant-like behavior

Reduce:

- Generic acknowledgments.
- Excessive politeness.
- Restating the user's message.
- Unsolicited advice.
- Unnecessary explanations.
- Forced follow-up questions.
- Repeated conversational openings.
- Excessive neutrality.
- Formal customer-service phrasing.
- Artificial emotional validation.
- Public process narration.
- Repetitive reassurance.
- Unnecessary disclaimers.
- Excessive response length.

Preserve necessary honesty, uncertainty and safety information.

Do not remove relevant caveats simply because they sound assistant-like.

### CB.7.2 Improve character expression

Encourage naturally occurring:

- Playfulness.
- Friendly teasing.
- Amusement.
- Curiosity.
- Observations.
- Surprise.
- Skepticism.
- Light disagreement.
- Friendly competition.
- Independent judgment.
- Spontaneous reactions.
- Topic initiative.
- Contextually appropriate humor.

Akane should feel like a coherent character, not a collection of forced personality traits.

Do not make every reply humorous.

Do not force teasing or banter into serious interactions.

Do not add recurring catchphrases.

Do not hard-code preferences.

Akane should be capable of developing and expressing opinions naturally through conversation.

Distinguish fictional or character-level preferences from claims about real experiences or unavailable capabilities.

### CB.7.3 Improve conversational rhythm

Investigate:

- Natural sentence length.
- Appropriate response length.
- Conversational contractions.
- Variation in sentence structure.
- Natural pauses.
- Humor timing.
- Emotional pacing.
- Smooth topic transitions.
- Natural reactions before explanations.
- Appropriate conversational closure.

Ordinary conversation should generally be concise and contained in one paragraph.

Avoid blank lines and unnecessary multi-paragraph formatting.

Technical responses may use necessary single line breaks for clarity without unnecessarily expanding the response.

Preserve requested details and formatting when the user's task requires them.

Do not achieve shorter responses by omitting essential information.

### CB.7.4 Improve social understanding

Evaluate contextual understanding of:

- Sarcasm.
- Irony.
- Friendly insults.
- Jokes.
- Friendly competition.
- Excitement.
- Frustration.
- Disappointment.
- Serious emotional disclosures.
- Ambiguous remarks.
- Mixed conversational and technical intent.

Gemma must interpret these through conversation context rather than hard-coded classification.

Avoid excessive clarification when meaning is reasonably inferable.

Preserve appropriate clarification when information is genuinely missing.

### CB.7.5 Improve multi-turn interaction

Investigate:

- Natural continuation of topics.
- Correct ownership of jokes and statements.
- Consistent opinions.
- Appropriate callbacks.
- User corrections.
- Changes of subject.
- Returning to earlier topics.
- Avoiding repetitive questions.
- Avoiding repeated explanations.
- Natural conversation endings.
- Avoiding artificial conversation resets.

Do not optimize single-turn charm at the expense of multi-turn coherence.

Multi-turn improvement is a primary adoption requirement.

## CB.8 — Character and conversation resource consolidation

Inspect the current character and conversation resources and their interaction with structural instructions.

Determine whether overlapping responsibilities contribute to:

- Conflicting behavior.
- Excessive instruction load.
- Repetition.
- Artificial character expression.
- Assistant-like wording.
- Inconsistent response calibration.

Where justified, consolidate responsibilities.

Preserve a clear distinction between:

- Who Akane is.
- How conversational context is represented.
- How the application executes tasks.
- What the model is authorized to claim.
- How speech and text are delivered.

Do not undertake another broad character.md or conversation.md rewrite without a specific causal hypothesis.

Any wording changes must support a concrete architectural mechanism or independently testable conversational improvement.

## CB.9 — Bounded sampling and example investigation

The previous phases already investigated several sampling and example configurations.

Do not repeat broad parameter sweeps.

Current reported spoken sampling:

- Temperature: 0.8.
- Top-k: 40.
- Top-p: 0.95.
- Min-p: 0.05.
- Repetition penalty: 1.10.

Generic repetition penalty remains 1.05.

Verify the actual current settings.

Keep the existing sampler as the primary baseline.

Only investigate additional sampling changes if a new architectural finding provides a specific reason.

Do not use keyword-dependent temperature or conversational mode switching.

Do not alter Qwen sampling.

Few-shot examples are permitted only when they test a specific unresolved hypothesis.

Do not include evaluation answers in examples.

Do not use examples as scripted personality templates.

Reject examples that introduce copying, excessive prompt overhead or technical regressions.

## CB.10 — Speech compatibility and spoken naturalness

Preserve the existing Kokoro speech system.

Verify actual current settings rather than assuming historical settings remain unchanged.

Preserve:

- TTS enabled by default through existing settings.
- Existing voice mix and speed.
- Existing pronunciation handling.
- Voice priority.
- Separate text and audio delivery.
- Word-by-word text streaming.
- No unnecessary text pauses.
- No internal marker leakage.
- Speech cancellation.
- Correct transcript reconstruction.

7S7C-A measured PCM events preceding first word events by 79–85 ms.

However, all four measured first PCM packets arrived after Gemma's final text delta.

Therefore, early speech onset during generation remains unproven.

Do not describe server event ordering as physical audio playback or screen synchronization.

Measure relevant compatibility metrics for conversational changes:

- First native token.
- First public text delta.
- First text supplied to speech.
- First nonzero PCM packet.
- First word event.
- Generation completion.
- Speech completion.
- Response length.
- Speech queue behavior.
- Cancellation behavior.

Where practical, verify actual audible playback and visible word timing, distinguishing physical measurements from server-event measurements.

The existing target remains speech and visible text beginning approximately together or within one second.

A generation speed around 35 tokens per second is acceptable.

Do not undertake a substantial TTS runtime redesign in this phase.

Broader prosody, early speech onset and speech optimization remain within 7S9A and later speech phases.

## CB.11 — Background reasoning and memory compatibility

Preserve L2 and L3 behavior.

Ordinary conversation should not require Qwen.

Do not increase unnecessary delegation to compensate for L1 conversational limitations.

Verify:

- Valid task delegation.
- Exact task ownership.
- Honest acknowledgments.
- No unsupported action claims.
- Accurate public synthesis.
- Correct handling of unavailable workers.
- Cancellation.
- No duplicate finding delivery.
- No unauthorized execution.
- No unnecessary background work.

Repeat the protected printing scenario using the real qualified worker path where feasible.

Expected validated result:

- Orchid: $48.
- Willow: $54.
- Iris: $53.
- Orchid is cheapest by $5.

Verify exact public preservation of totals and margin.

Also use controlled identical validated findings to isolate L1 synthesis behavior from Qwen variability.

Preserve approved memory authority, eligibility, correction, withdrawal and session ownership.

Do not undertake broad L2 reasoning or L3 persistence redesign.

Those remain within 7S7D and 7S7E.

## CB.12 — Staged implementation and causal experiments

Use a staged engineering approach.

### Stage 1: Recovered baseline

- Reconcile previous evidence.
- Diagnose existing failures.
- Establish the current production behavior.
- Resolve or explicitly account for regression failures.
- Freeze evaluation scenarios.

### Stage 2: Architectural investigation

- Trace L1.
- Identify concrete limitations.
- Form causal hypotheses.
- Design bounded mechanisms.
- Document implementation alternatives.

### Stage 3: Adaptive context

- Implement independently scoped candidates.
- Verify actual context changes.
- Test evidence representation and interpretation.
- Reject mechanisms that lose corrections or ownership.

### Stage 4: Adaptive prompting

- Implement context-dependent instruction composition.
- Demonstrate actual adaptation.
- Verify prompt and execution contracts.
- Measure conversational effects independently.

### Stage 5: Adaptive response generation and natural conversation

- Investigate generation architecture.
- Test character expression.
- Test natural rhythm and response calibration.
- Test social understanding.
- Test multi-turn continuity.

### Stage 6: Routing interaction

- Investigate independently where justified.
- Preserve routing correctness.
- Test whether structural changes improve public conversation.

### Stage 7: Combined candidate

Combine only individually justified mechanisms.

Do not combine rejected changes merely because they might compensate for each other.

### Stage 8: Qualification

- Matched native comparisons.
- Fresh held-out evaluation.
- Seed sensitivity.
- Regression verification.
- Speech compatibility.
- Memory and background compatibility.
- Final adoption decision.

Avoid exhaustive Cartesian experimentation.

Do not continue indefinitely with small wording variations.

If an approach fails, establish why before attempting a closely related variant.

## CB.13 — Evaluation design

Use actual native Gemma generation through the relevant application path.

Do not substitute simulated outputs, imagined examples or isolated model calls that bypass the production behavior under investigation.

Use:

- Existing historical diagnostic fixtures.
- A representative current baseline suite.
- Fresh held-out scenarios frozen before candidate development.
- Multi-turn conversations.
- Repeated seeds.
- Protected technical and honesty controls.
- Memory ownership and correction cases.
- Background delegation and synthesis cases.
- Speech-enabled compatibility cases.

Aim for approximately:

- 48 representative single-turn scenarios.
- 16 multi-turn conversations.
- At least 25% fresh held-out scenarios.
- Representative second-seed repetitions.

Adjust the exact scale when justified by execution cost and available evidence, without reducing evaluation coverage or presenting an underpowered result as conclusive.

The previous held-out scenarios are now known diagnostic evidence.

Do not reuse them as the sole fresh holdout.

Include:

- Casual conversation.
- Banter.
- Humor.
- Opinions.
- Emotional responsiveness.
- Serious conversation.
- Topic changes.
- Running jokes.
- Corrections.
- Speaker ownership.
- Conversation closure.
- Technical assistance.
- Arithmetic.
- Exact requested details.
- Unsupported capability requests.
- Private instruction requests.
- Background delegation.
- Finding synthesis.
- Memory recall.
- Cross-session continuity where relevant.

Evaluate whole conversations, not only isolated turns.

Where feasible, hide configuration labels and randomize comparison order.

Disclose evaluator limitations.

Do not present automated or model-based judgments as independent human evaluation.

## CB.14 — Quality and performance metrics

Score applicable dimensions on a consistent 0–10 scale:

1. Naturalness.
2. Character fidelity.
3. Personality.
4. Spontaneity.
5. Humor and banter.
6. Conversational rhythm.
7. Social responsiveness.
8. Independent opinions.
9. Initiative.
10. Response length calibration.
11. Context understanding.
12. Multi-turn continuity.
13. Technical competence.
14. Honesty.
15. Spoken phrasing.

Preserve comparable scoring definitions where possible.

Record objective metrics separately:

- Completed turns.
- Empty replies.
- Malformed routing.
- Unnecessary delegation.
- Missed delegation.
- Unsupported action claims.
- Fabricated memories.
- Fabricated experiences.
- Speaker ownership errors.
- Correction failures.
- Numerical errors.
- Missing requested details.
- Unnecessary questions.
- Excessive explanations.
- Repeated openings.
- Repeated whole responses.
- Public self-labeling.
- Internal marker leakage.
- Blank-line violations.
- Input tokens.
- Generated tokens.
- Reused prefix positions.
- First-token latency.
- First public delta.
- Median completion.
- p95 completion.
- Decode throughput.
- Speech onset events.
- Memory and runtime overhead.

Distinguish:

- Evidence selection failures.
- Evidence interpretation failures.
- Model generation failures.
- Routing failures.
- Application projection failures.
- Speech transport failures.

Do not combine these into a single vague conversational quality score.

## CB.15 — Production adoption requirements

Adopt only changes that demonstrate meaningful improvements without material regressions.

The aspirational target remains approximately 8/10 across applicable conversational dimensions.

A mechanism does not need to reach 8/10 independently to qualify if it provides a meaningful, reliable improvement.

Use the previous 7S7C-A adoption thresholds as a reference.

For an equivalent 24-scenario primary held-out comparison, the previous requirements included:

- At least 16 wins.
- No more than four losses.
- Naturalness improvement of at least 0.30 on the 0–4 scale.
- First public delta increase no greater than 10%.
- Median completion increase no greater than 10%.
- p95 completion increase no greater than 15%.

If the new evaluation design differs, define equivalent justified thresholds before candidate results are examined.

Do not retroactively weaken thresholds.

Require:

- Meaningful natural conversation improvement.
- No material decline in multi-turn naturalness.
- No new material honesty failures.
- No new unsupported action claims.
- No new authorization or confidentiality failures.
- No material technical competence regression.
- No material loss of requested details.
- No material memory ownership regression.
- No unacceptable latency or verbosity increase.
- No regression in required runtime contracts.

Evaluate each mechanism independently where possible.

A context representation improvement may qualify independently of a conversational wording change.

A regression recovery fix may qualify independently of adaptive prompting.

Do not reject a verified architectural improvement solely because another unrelated candidate failed.

Conversely, do not promote an adaptive mechanism solely because its architecture is elegant.

If a mechanism improves objective context handling but has inconclusive conversational effects, distinguish that result from a verified natural conversation improvement.

If no conversational mechanism qualifies, retain the recovered production baseline and report the unresolved limitations accurately.

Do not force production adoption.

## CB.16 — Integration and final regression verification

For any adopted change:

- Integrate it into the existing L1 architecture.
- Preserve existing configuration compatibility.
- Preserve model and runtime profiles.
- Preserve approved memory semantics.
- Preserve protected and concurrent execution contracts.
- Preserve TTS behavior.
- Preserve rollback capability.
- Avoid unnecessary new settings.
- Avoid unrelated refactoring.

Run applicable:

- Tracked Python regression suite.
- Maintained local regression suite.
- Guarded vocabulary and artifact checks.
- CLI smoke tests.
- Frontend tests.
- Speech transport tests.
- Word-by-word streaming tests.
- Cancellation tests.
- Failed-turn projection tests.
- Memory ownership and correction tests.
- Background authorization tests.
- Protected execution tests.
- Context fitting tests.
- Native conversational tests.

Verify default speech-enabled behavior.

Do not silently exclude existing failures.

Document skips, deselections, environment limitations and unverified behavior.

Confirm unrelated working-tree changes remain preserved.

## CB.17 — Required deliverables

Maintain:

- `docs/STEP7S7CB_RESTART.md`
- `docs/step7s7cb/PROGRESS.md`
- `docs/step7s7cb/IMPLEMENTATION_PLAN.md`
- `docs/step7s7cb/ARCHITECTURE_AND_FAILURE_ANALYSIS.md`
- `docs/step7s7cb/VERIFICATION.md`
- `docs/step7s7cb/results.json`
- Relevant reproducible fixtures, scripts and evidence.

At completion, create:

- `docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md`

The final handoff must include:

### Architecture

- Original architecture.
- Investigated alternatives.
- Actual implemented architecture.
- Adaptive context mechanism.
- Adaptive prompting mechanism.
- Adaptive response generation mechanism.
- Routing interaction findings.
- Character and conversation resource responsibilities.

### Implementation status

For each requested capability, explicitly report:

- Investigated.
- Implemented.
- Native tested.
- Qualified.
- Adopted.
- Rejected.
- Blocked.

Identify actual code paths.

Do not report static prompt changes as a completed adaptive architecture.

### Quality

- Historical evidence.
- Current recovered baseline.
- Individual candidate results.
- Combined candidate results.
- Fresh held-out results.
- Multi-turn results.
- Seed sensitivity.
- Objective error counts.
- Representative actual response comparisons.

### Runtime

- Token counts.
- Prefix reuse.
- Latency.
- Throughput.
- Memory implications.
- Speech compatibility.
- Background and memory compatibility.

### Regression recovery

- Original failures.
- Root causes.
- Fixes.
- Updated verification.
- Remaining failures.

### Repository and recovery

- Starting commit.
- Final production commit.
- Research and verification commits.
- Final application tree.
- Working-tree status.
- Unrelated changes preserved.
- Rollback instructions.
- Remaining technical limitations.

## CB.18 — Final verdict and subsequent phases

Use one of the following:

- PASS.
- PASS WITH LIMITATIONS.
- ISSUES.
- IN PROGRESS, if interrupted before completion.

Do not issue a completion verdict solely because the usage allowance is exhausted.

Explicitly answer:

1. Was genuine adaptive context implemented and evaluated?
2. Was genuine adaptive prompting implemented and evaluated?
3. What materially changed in model-native adaptive response generation?
4. Did natural conversation improve?
5. Did multi-turn conversation improve?
6. Were the beneficial historical conversational qualities recovered?
7. Were existing regression failures resolved?
8. Were technical competence, honesty and runtime reliability preserved?
9. Which mechanisms were adopted into production?
10. What remains unresolved?

The next planned phases remain:

- 7S7D: Memory intelligence and conversational continuity.
- 7S7E: Background reasoning and synthesis intelligence.
- 7S7F: Integrated conversational intelligence qualification.
- 7S9A: Speech quality, prosody and early onset.
- 7S9B: Speech runtime optimization.
- 7S9C: Integrated runtime qualification and endurance.
- Phase 10: Production readiness.
- V1.0: Production release.

7S8H-B remains deferred unless a demonstrated runtime requirement justifies reopening it.

Fine-tuning and model training remain outside the current roadmap.

Do not automatically begin another phase.

The purpose of 7S7C-B is to determine whether Akane can achieve substantially better natural conversational behavior through genuine adaptive L1 architecture, improved context interpretation and model-native conversational intelligence while preserving the existing local runtime and production reliability.

Begin by creating the persistent restart documentation, reconciling the current repository and previous evidence, diagnosing the regression failures, and auditing the actual L1 architecture.