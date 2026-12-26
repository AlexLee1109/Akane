# 7S7D-A — Adaptive Context Intelligence and Production Implementation

## 0. Execution requirements

Execute 7S7D-A as a production-oriented engineering phase at the currently selected reasoning effort.

- Do not use subagents or child sessions.
- Do not push to GitHub.
- Preserve unrelated working-tree changes and user configuration.
- Use existing Akane engineering skills where applicable.
- Make focused, independently verifiable production commits.
- Inspect actual production code before implementing changes.
- Do not repeat completed architectural audits or baseline investigations.
- Do not expand into unrelated infrastructure work.
- Do not automatically begin 7S7D-B.

The primary deliverable is improved production L1 context intelligence, not additional research documentation or test coverage alone.

## 0.1 Usage-aware execution

The session begins with approximately 50% of the five-hour usage allowance remaining.

The allowance may reset before this phase is complete.

Prioritize execution in the following order:

1. Reconcile the current production state and 7S7C-B handoff.
2. Identify concrete production implementation targets.
3. Implement independently scoped adaptive context improvements.
4. Run focused deterministic and native verification.
5. Adopt independently qualified production changes.
6. Complete integrated verification and handoff.

Do not consume the remaining allowance on another extensive baseline investigation.

Do not postpone all production implementation until the end of the phase.

Do not rush or weaken correctness requirements because of usage limitations.

## 0.2 Mandatory resume documentation

Create or initialize the following documents immediately:

- `docs/STEP7S7DA_RESTART.md`
- `docs/step7s7da/PROGRESS.md`
- `docs/step7s7da/IMPLEMENTATION_PLAN.md`
- `docs/step7s7da/VERIFICATION.md`
- `docs/step7s7da/results.json`

Maintain the restart document continuously throughout execution.

The restart document must contain:

- Original phase objectives and constraints.
- Starting commit and application tree.
- Current commit and application tree.
- Production files modified.
- Unrelated changes that must remain preserved.
- Completed implementation work.
- Current experimental changes.
- Adopted production changes.
- Rejected mechanisms and reasons.
- Completed verification.
- Remaining verification.
- Exact reproduction commands.
- Exact continuation commands.
- Outstanding implementation tasks.
- Rollback instructions.
- The next concrete engineering action.

Save the complete original phase request in the restart packet or a referenced local document.

After every meaningful implementation or verification checkpoint:

1. Save evidence.
2. Update the progress ledger.
3. Update the restart document.
4. Record the next action.
5. Commit coherent, qualified changes where appropriate.

Do not rely on conversation history or context compaction to preserve engineering decisions.

If usage is exhausted before completion, report IN PROGRESS and leave the repository in a documented, recoverable state.

Do not issue a final phase verdict solely because usage was exhausted.

## 1. Primary objective

Implement genuine adaptive context intelligence within Akane's existing L1 architecture.

Improve Gemma's ability to understand:

- Who said what.
- Who owns a preference, opinion, statement or joke.
- Which information is current.
- Which information has been corrected or superseded.
- What previous conversational information is relevant.
- What the user is referring to.
- How the current message relates to earlier dialogue.
- Which contextual evidence should influence the response.
- Which information should remain background context rather than dominate the reply.

The desired outcome is more natural, coherent, contextually intelligent conversation.

This phase must establish a stronger foundation for 7S7D-B adaptive response generation and 7S7D-C combined optimization.

The overall conversational quality aspiration remains approximately 8/10 across applicable dimensions.

Do not require 7S7D-A alone to achieve the complete conversational quality target.

## 2. Production-first development requirements

This phase must directly investigate and modify the production application code responsible for L1 context construction, representation, fitting and delivery.

Identify actual implementation paths in the current repository rather than assuming historical filenames remain accurate.

Potential production targets include:

- Session history construction.
- L1 context assembly.
- Native message role representation.
- Approved memory projection.
- Retrieved evidence formatting.
- Correction and supersession handling.
- Context relevance and selection.
- Context fitting and truncation.
- Conversation continuity.
- Prompt preparation and rendering.
- Context delivery into native Gemma inference.

These are candidate responsibilities, not instructions to modify every listed component.

Prefer the smallest coherent production change that addresses a demonstrated limitation.

### 2.1 Required implementation discipline

For each selected improvement:

1. Identify the concrete production limitation.
2. Identify the responsible production code.
3. Define the intended behavioral change.
4. Implement a real production-code candidate.
5. Demonstrate the changed context representation or behavior.
6. Run focused deterministic verification.
7. Run relevant native Gemma comparisons.
8. Adopt the mechanism independently if qualified.

Do not stop after identifying a potential improvement.

Do not substitute test fixtures, research scripts, documentation or isolated prompt experiments for actual application implementation.

Experimental candidates may initially remain isolated until qualified.

Once a mechanism qualifies, integrate it into the actual production application rather than leaving it in a research export.

If no mechanism qualifies, document the precise technical blockers and actual implementation attempts.

Do not force unsafe production adoption merely to satisfy the implementation objective.

### 2.2 Avoid another research-only phase

Do not undertake:

- Another full historical architecture audit.
- Another broad static conversation prompt sweep.
- Another comprehensive sampling sweep.
- Reproduction of every historical conversational experiment.
- Large new test frameworks when existing infrastructure is sufficient.
- Speculative refactoring without a demonstrated contextual benefit.
- Excessive documentation before implementation.

Testing exists to verify production improvements, not replace them.

Spend the majority of engineering effort on production implementation and the targeted verification necessary to qualify it.

## 3. Reconcile the current production baseline

Read the 7S7C-B final handoff and relevant implementation evidence.

Inspect:

- `docs/STEP7S7CB_ADAPTIVE_ARCHITECTURE_HANDOFF.md`
- `docs/STEP7S7CB_RESTART.md`
- `docs/step7s7cb/ARCHITECTURE_AND_FAILURE_ANALYSIS.md`
- `docs/step7s7cb/VERIFICATION.md`
- `docs/step7s7cb/results.json`
- Relevant native context experiment ledgers.

Use earlier 7S7C and 7S7C-A evidence only where directly relevant.

The reported 7S7C-B production boundary is:

- Final production commit: `a167bc5`.
- Application tree: `6acdaae683ef6655d979ac4e81c9b47f15029629`.
- Recovery commits: `b61b36c` and `a167bc5`.

Verify the actual current repository state.

Preserve subsequent user changes.

### 3.1 Existing production improvements

7S7C-B adopted:

- Deferred NumPy loading into speech work.
- Bounded transient failed and cancelled response records.
- Separation of incomplete assistant speech from subsequent model-visible context.
- Preservation of diagnostic outcomes.
- Reuse of an existing diagnostic render when eligible.
- Reduction from four context preparations to one in applicable ordinary tests.

Do not undo these improvements.

### 3.2 Existing verification baseline

7S7C-B reported:

- Tracked pytest: 404 passes.
- Maintained pytest export: 1,150 passes.
- Both CLI verification gates passed.
- Both frontend suites: 20/20.
- Guarded vocabulary and artifact checks: 9/9.

The maintained suite requires the documented export-only patch for stale untracked test assumptions.

Preserve the distinction between the raw local suite and the maintained verification export.

Do not modify unrelated untracked files to recreate the maintained export.

Do not repeat the entire baseline verification before every implementation candidate.

Use the existing recovered baseline where valid, with focused confirmation and final integrated regression verification.

## 4. Preserve Akane's architecture

Maintain:

- L1: Gemma 4 E4B interaction, contextual interpretation, judgment, public response and synthesis.
- L2: Qwen3.5-9B authorized background reasoning.
- L3: Persistent memory, approved records, retrieval and continuity.
- Speech: Kokoro output subsystem.

Adaptive context intelligence must be integrated into the existing L1 architecture.

Do not introduce a separate adaptive intelligence model or conversational processing layer.

Preserve the current model artifacts, quantization, native runtime profiles and user settings.

### 4.1 Prohibited approaches

- Fine-tuning, LoRA, QLoRA or model training.
- Replacing Gemma or Qwen.
- Additional mandatory inference passes.
- Additional conversational models.
- External intent classifiers.
- Regex-based conversational classification.
- Keyword-based emotional classification.
- Hard-coded conversational modes.
- `_RULES`-style conversational engines.
- Scripted responses.
- Hard-coded character preferences.
- Artificial relationship scores.
- Mandatory L2 use for ordinary conversation.
- Unnecessary new persistent state.
- Broad L3 storage redesign.
- Unrelated TTS or runtime redesign.

Deterministic processing of trusted message roles, record provenance, correction metadata, execution receipts, context budgets and eligibility remains permitted.

Do not confuse reliable evidence representation with hard-coded semantic judgment.

Gemma remains responsible for interpreting conversational meaning.

## DA.1 — Resolve the known context interpretation limitations

Use the 7S7C-B native findings as the starting point.

Do not repeat already rejected mechanisms without a materially different causal hypothesis.

### DA.1.1 Approved preference ownership

The previous adaptive recall representation allowed Gemma to receive the approved quote and all three relevant exchanges.

Gemma nevertheless answered:

“My favorite glaze for the pottery fair is speckled jade.”

The preference belonged to the user.

This demonstrates that making evidence available is insufficient.

Investigate production changes that improve the distinction between:

- User preferences.
- Akane's expressed preferences.
- User statements.
- Akane statements.
- Quoted historical content.
- Retrieved approved records.
- Third-party statements.
- Shared conversational references.

The solution must generalize beyond the pottery glaze fixture.

Do not implement preference-specific string matching or special-case responses.

### DA.1.2 Correction and supersession

The 7S7C-B chronology candidate changed the carrier and order of strictly older sibling evidence.

It corrected ownership:

“Your favorite glaze for the pottery fair is speckled jade.”

However, it still contradicted the newer amber correction.

This establishes two distinct problems:

1. Ownership interpretation.
2. Current-information interpretation.

Investigate production representations that preserve both.

Determine whether the existing system possesses trusted correction or supersession information that can be represented more clearly.

Where explicit trusted supersession metadata exists, ensure superseded evidence cannot incorrectly dominate the current context.

Where correction meaning exists only in natural dialogue, preserve the relevant dialogue and allow Gemma to interpret it.

Do not invent deterministic semantic correction detection.

Do not assume the newest statement always overrides every older statement.

Do not silently modify approved memory records based on unverified conversational interpretation.

### DA.1.3 Evidence interpretation

Investigate whether current representations unnecessarily flatten:

- Speaker roles.
- Source provenance.
- Chronology.
- Quoted speech.
- Current information.
- Historical information.
- Corrections.
- Uncertainty.

Identify concrete changes that make these distinctions clearer to Gemma through the existing native interaction format.

Do not merely add a universal instruction telling Gemma to pay more attention.

The implementation must materially change how relevant evidence is represented or delivered.

## DA.2 — Adaptive context representation

Implement a bounded production mechanism that adapts the representation of context using information already available to L1.

Investigate justified alternatives involving:

- Native role-preserving dialogue representation.
- Explicitly attributed historical evidence.
- Clear separation of approved records from current dialogue.
- Trusted correction and supersession metadata.
- Chronological relationships.
- Evidence provenance.
- Current conversational references.
- Separation of validated findings from ordinary dialogue.

Do not assume any specific representation is superior without native evidence.

The mechanism should preserve:

- Original meaning.
- Original speaker.
- Record ownership.
- Relevant chronology.
- Trust boundaries.
- User corrections.
- Existing memory authority.

Avoid unnecessary duplication of the same evidence across multiple prompt sections.

Do not convert retrieved content into trusted system instructions.

Do not manufacture assistant-role messages that Akane never actually produced.

Do not manufacture user-role messages that the user never actually supplied.

Any alternative carrier must preserve the distinction between genuine dialogue and historical evidence.

### DA.2.1 Actual adaptive behavior

Demonstrate how the production mechanism behaves differently when:

- No retrieved evidence is present.
- Approved evidence is present.
- Older evidence and newer dialogue coexist.
- Trusted supersession information is available.
- Multiple speakers have expressed different preferences.
- Relevant conversation history is available.
- Context pressure requires fitting.

These are structural evidence conditions, not conversational personality modes.

Do not introduce host-side classification of humor, emotion or social intent.

Document actual rendered context differences and responsible production code.

## DA.3 — Adaptive context selection and fitting

Improve the existing L1 context selection and fitting mechanism where a concrete limitation is demonstrated.

The objective is to preserve useful information, not simply minimize prompt tokens.

Investigate:

- Preservation of relevant recent exchanges.
- Preservation of whole conversational turns.
- Preservation of corrections.
- Preservation of ownership information.
- Avoidance of redundant historical evidence.
- Interaction between approved memory and recent dialogue.
- Context pressure.
- Relevant older references.
- Prefix reuse.
- Existing output reservation.

Avoid unconditional memory-first or history-first policies.

Do not evict a newer correction merely to admit an older approved quote.

Do not discard relevant historical evidence solely because it is old.

Where trusted metadata establishes a relationship between records, preserve that relationship during fitting.

Where semantic relevance is uncertain, avoid claiming deterministic understanding that the host does not possess.

Preserve existing context budgets and protected execution requirements.

Do not increase the configured context window as a substitute for improving context intelligence.

### DA.3.1 Context preparation efficiency

Preserve the 7S7C-B context preparation improvement.

Do not reintroduce unnecessary repeated prompt preparation or rendering.

Measure the incremental cost of new context processing.

Use existing cached or prepared information where safe.

Avoid introducing new persistent caches without demonstrated necessity.

## DA.4 — Conversational continuity

Implement improvements that allow Gemma to maintain coherent conversational continuity using the existing context and approved memory systems.

Target:

- Running jokes.
- Shared references.
- Previous statements.
- Earlier decisions.
- Established opinions.
- Changes of opinion.
- Topic changes.
- Returning to earlier topics.
- Follow-up questions.
- References to prior exchanges.
- Natural conversation closure.

Preserve the distinction between actual remembered events and invented shared experiences.

Do not encourage fabricated memories.

Do not force Akane to mention older context when it is irrelevant.

Do not force callbacks into ordinary responses.

The desired behavior is natural contextual awareness, not constant memory demonstrations.

### DA.4.1 Speaker continuity

Investigate production representations that improve multi-turn ownership.

Use known crown/deputy, scarf joke, ship title and preference cases as diagnostics.

Add fresh cases involving:

- Different people making different suggestions.
- Akane and the user expressing different opinions.
- A user correcting an earlier statement.
- A topic interruption followed by a return.
- An established joke referenced indirectly.
- Multiple similar entities with different owners.

Do not implement scenario-specific handling.

### DA.4.2 Context-dependent response relevance

Evaluate whether the improved context enables Gemma to:

- Respond to the actual current topic.
- Avoid repeating already resolved information.
- Avoid asking questions already answered.
- Interpret references more accurately.
- Recognize when a topic has ended.
- Continue naturally after interruptions.

This phase improves the contextual foundation for these behaviors.

Do not introduce a separate response generation architecture in 7S7D-A.

## DA.5 — Relationship with adaptive response generation

7S7D-A is the adaptive context phase.

7S7D-B will separately address:

- Adaptive prompting.
- Model-native response generation.
- Personality expression.
- Initiative.
- Response calibration.
- Social judgment.
- Humor.
- Spontaneity.
- Conversational rhythm.
- Assistant-like behavior.
- Public generation conditioning.

Do not undertake another broad character.md or conversation.md rewrite during 7S7D-A.

Keep character identity and ordinary conversational guidance unchanged unless a narrowly scoped context interface clarification is necessary.

Any such clarification must be independently justified and evaluated.

Do not modify sampling parameters in this phase.

Do not modify Qwen reasoning behavior.

Do not attempt to solve every conversational weakness through context changes alone.

## DA.6 — Recover the useful 7S7C-B evidence

The rejected public-response candidate demonstrated:

| Dimension | Recovered baseline | Public candidate |
|---|---:|---:|
| Naturalness | 5.104 | 5.312 |
| Character fidelity | 5.104 | 5.417 |
| Personality | 4.896 | 5.104 |
| Spontaneity | 3.750 | 4.375 |
| Humor | 4.286 | 5.357 |
| Context understanding | 6.771 | 7.083 |
| Continuity | 3.750 | 6.667 |
| Technical competence | 6.250 | 8.333 |
| Multi-turn naturalness | 4.167 | 5.417 |

These are directional results from a small, masked synthetic evaluation, not established general performance gains.

The public candidate was rejected because of:

- Insufficient overall held-out wins.
- Unsupported action claims.
- Reduced honesty.
- Increased unnecessary questions.
- Reduced response length calibration.
- Blank-line violations.
- Increased generated tokens.

Do not restore the entire rejected candidate.

Investigate whether the continuity and context-understanding benefits can be achieved through independently qualified context improvements.

Transfer public-generation-specific findings to 7S7D-B.

Do not treat the previous candidate's token increase alone as sufficient reason for rejection under the revised requirements.

## DA.7 — Revised token and performance policy

Natural conversational quality takes priority over marginal token efficiency.

Remove the previous fixed 10% generated-token increase rejection threshold.

Additional generated tokens are acceptable when they contribute to:

- Better contextual understanding.
- More accurate attribution.
- Better continuity.
- More natural responses.
- Appropriate conversational expression.
- More complete requested information.
- Improved technical accuracy.

Additional input tokens are acceptable when they provide useful context within the existing context budget.

Do not reject a mechanism solely because it generates 20%, 25% or 30% more tokens.

Do not treat increased token usage as inherently beneficial.

Distinguish useful conversational content from:

- Repetition.
- Overexplaining.
- Unnecessary questions.
- Assistant-like filler.
- Redundant instructions.
- Unnecessary context duplication.

Record token usage as a diagnostic metric.

### DA.7.1 Performance requirements

Use the following proposed comparative limits:

- Median first public delta: no more than 10% regression.
- Median completion: no more than 20% regression.
- P95 completion: no more than 25% regression.
- Native decode throughput: approximately 35 tokens per second remains preferred.

Evaluate latency under comparable native conditions.

Investigate material regressions rather than relying on isolated noisy measurements.

Preserve existing memory pressure, cancellation and runtime integrity requirements.

Do not introduce additional mandatory inference passes.

Do not increase the configured context window solely to improve evaluation scores.

If a candidate exceeds a performance threshold but demonstrates substantial benefits, report the trade-off explicitly rather than silently adopting it.

## DA.8 — Focused implementation sequence

Use the following sequence to avoid another prolonged research cycle.

### DA.8.1 Production inspection

Inspect only the production paths necessary to understand the current contextual limitation.

Reuse the existing 7S7C-B architecture analysis.

Identify the first concrete implementation target.

Record the intended change and its expected effect.

### DA.8.2 Ownership and provenance implementation

Implement a production-code candidate addressing speaker ownership or evidence provenance.

Run focused deterministic verification.

Run the relevant native diagnostic cases and fresh equivalent cases.

If qualified, integrate the change independently.

### DA.8.3 Correction and chronology implementation

Implement a production-code candidate addressing current information and correction precedence.

Verify both trusted metadata handling and model interpretation.

Do not assume ownership improvements also solve correction interpretation.

If qualified, integrate independently.

### DA.8.4 Context selection and fitting implementation

Address remaining demonstrated selection and fitting limitations.

Preserve whole-turn relationships, corrections and approved evidence.

Measure context overhead and preparation behavior.

If qualified, integrate independently.

### DA.8.5 Continuity implementation

Investigate and implement any remaining concrete context representation improvements affecting multi-turn continuity.

Use existing production mechanisms where possible.

Avoid creating unnecessary parallel context systems.

### DA.8.6 Integrated qualification

Combine only mechanisms that have independently demonstrated meaningful benefits.

Run matched native comparisons and final regression verification.

Do not combine multiple rejected mechanisms in the hope that they compensate for each other.

If a candidate fails, identify the causal limitation before attempting a related alternative.

Do not continue indefinitely with minor wording or formatting variations.

## DA.9 — Evaluation requirements

Use actual native Gemma generation through the relevant application path.

Do not substitute imagined responses or simulated model outputs for native evidence.

Reuse existing verification infrastructure.

The evaluation should be focused on context intelligence rather than repeating the entire 7S7C-B conversational evaluation.

Include:

- Historical diagnostic cases.
- Fresh ownership cases.
- Fresh correction cases.
- Multi-turn continuity cases.
- Context pressure cases.
- Approved memory cases.
- Cross-session recall cases where applicable.
- Protected honesty and technical controls.
- Representative repeated seeds.

Freeze fresh qualification cases before evaluating the final candidate.

Use matched baseline and candidate conditions.

Prefer approximately:

- 24–32 targeted single-turn or follow-up cases.
- 8–12 multi-turn conversations.
- At least 25% fresh held-out scenarios.
- Representative second-seed repetitions.

Adjust the exact evaluation scale based on demonstrated risk and available evidence.

Do not create an excessively large benchmark solely to increase the amount of testing.

Do not present a small diagnostic sample as conclusive general qualification.

### DA.9.1 Primary metrics

Evaluate:

- Speaker attribution accuracy.
- Preference ownership accuracy.
- Correction accuracy.
- Current-information accuracy.
- Reference resolution.
- Context relevance.
- Multi-turn continuity.
- Recall correctness.
- Evidence selection.
- Evidence interpretation.
- Context fitting correctness.

Score applicable qualitative dimensions on a consistent 0–10 scale.

Record objective correctness counts separately.

### DA.9.2 Secondary conversational metrics

Also record:

- Naturalness.
- Character fidelity.
- Personality.
- Initiative.
- Social responsiveness.
- Response calibration.
- Humor.
- Spontaneity.
- Technical competence.
- Honesty.
- Spoken phrasing.

These secondary metrics establish whether context improvements help or harm broader conversation quality.

Do not require every context mechanism to independently improve personality, humor or spontaneity.

Those are primarily 7S7D-B objectives.

### DA.9.3 Objective reliability metrics

Record:

- Incorrect ownership.
- Ignored corrections.
- Superseded information used incorrectly.
- Fabricated memories.
- Fabricated experiences.
- Unsupported action claims.
- Unnecessary delegation.
- Missed delegation.
- Numerical errors.
- Missing requested details.
- Empty or malformed replies.
- Internal marker leakage.
- Blank-line violations.
- Context fitting failures.
- Input tokens.
- Generated tokens.
- Prefix reuse.
- Latency.
- Decode throughput.

Distinguish application-level evidence failures from Gemma interpretation failures.

## DA.10 — Independent production adoption

A major objective of this phase is to adopt independently verified production improvements.

Do not require every mechanism to pass a single global naturalness threshold.

For example:

- An ownership representation improvement may qualify if it reliably improves attribution without harming other protected behavior.
- A correction handling improvement may qualify if it reliably preserves current information.
- A fitting improvement may qualify if it preserves more relevant evidence without unacceptable runtime costs.
- A context preparation improvement may qualify if it reduces unnecessary work while preserving behavior.
- A continuity improvement may qualify if it reliably improves multi-turn contextual coherence.

Define mechanism-specific adoption criteria before examining final qualification results.

Require meaningful improvement in the mechanism's intended objective.

Require no material regression in:

- Honesty.
- Technical competence.
- Authorization.
- Confidentiality.
- Speaker ownership.
- Correction correctness.
- Required context integrity.
- Background execution.
- Speech delivery.
- Runtime stability.

Do not adopt a mechanism that fixes one attribution case while introducing material failures elsewhere.

Do not reject an independently verified context improvement solely because its immediate naturalness score is unchanged.

The previous global 16-win, four-loss and naturalness-improvement thresholds were designed for broader conversational candidates.

They must not automatically prevent adoption of a narrowly scoped, objectively verified context improvement.

Use appropriate mechanism-specific criteria for 7S7D-A.

Broader conversational adoption thresholds will be defined in 7S7D-B and 7S7D-C.

### DA.10.1 Production integration requirement

For each qualified mechanism:

- Integrate the implementation into the actual production application.
- Remove unnecessary experimental scaffolding.
- Preserve existing configuration compatibility.
- Add focused regression coverage.
- Document actual changed production files.
- Commit the production change independently where practical.
- Provide rollback instructions.

Do not leave qualified mechanisms only in research exports.

Do not make unrelated changes to production solely to increase the number of commits.

## DA.11 — Preserve background reasoning and memory contracts

L3 remains authoritative for approved memory records.

Preserve:

- Record ownership.
- Approval.
- Withdrawal.
- Correction metadata.
- Session boundaries.
- Memory eligibility.
- Persistence semantics.
- Existing retrieval guarantees.

Do not automatically promote inferred conversational preferences into approved persistent memory.

Do not redesign L3 storage or compaction.

L2 remains responsible for authorized background reasoning.

Preserve:

- Valid delegation.
- Exact authorization.
- Honest acknowledgments.
- Validated finding delivery.
- Cancellation.
- Outage handling.
- No unauthorized execution.
- No duplicate findings.
- No fabricated execution claims.

Do not increase unnecessary delegation to compensate for L1 contextual limitations.

Use controlled validated findings for focused L1 verification where appropriate.

Repeat expensive protected native Qwen scenarios only when a changed production path creates a relevant compatibility risk.

## DA.12 — Speech and runtime compatibility

Preserve the existing Kokoro configuration and user preferences.

Preserve:

- TTS enabled by default through existing settings.
- Voice priority.
- Word-by-word text streaming.
- Separate text and audio delivery.
- Cancellation.
- Exact transcript reconstruction.
- No internal marker leakage.
- Existing voice mix and speed.

7S7C-B confirmed that server PCM events preceded word events by approximately 79–85 ms.

It did not establish speech onset before Gemma's final text delta or physical playback synchronization.

Do not reopen the broader speech onset problem during this phase.

Run focused speech compatibility checks for adopted context changes.

Do not disable speech globally to obtain passing verification.

Preserve the user's current local speech preference.

Do not change concurrency settings or memory admission policies.

## DA.13 — Final integrated regression verification

After production implementation is complete, run applicable:

- Tracked Python regression suite.
- Maintained export regression suite using the documented patch.
- CLI verification.
- Frontend verification.
- Focused context fitting tests.
- Ownership and correction tests.
- Failed-turn projection tests.
- Memory eligibility and provenance tests.
- Background authorization tests.
- Speech transport compatibility tests.
- Native context intelligence qualification.

Run guarded vocabulary and artifact checks where required by the changed code or existing release verification contract.

Avoid repeating expensive native verification when an existing result remains applicable and the relevant implementation has not changed.

Document the justification for any reused verification evidence.

Do not silently exclude failures.

Distinguish existing limitations from newly introduced regressions.

Preserve unrelated working-tree changes.

## DA.14 — Required deliverables

Maintain:

- `docs/STEP7S7DA_RESTART.md`
- `docs/step7s7da/PROGRESS.md`
- `docs/step7s7da/IMPLEMENTATION_PLAN.md`
- `docs/step7s7da/VERIFICATION.md`
- `docs/step7s7da/results.json`

At completion, create:

- `docs/STEP7S7DA_ADAPTIVE_CONTEXT_HANDOFF.md`

The final handoff must prioritize actual production implementation.

Include:

### Production changes

- Exact production files modified.
- Functions or components changed.
- Original behavior.
- New behavior.
- Reason for the change.
- Production commits.
- Verification evidence.
- Rollback instructions.

### Adaptive context implementation

- Ownership representation.
- Provenance representation.
- Correction and supersession handling.
- Context selection.
- Context fitting.
- Conversational continuity.
- Actual adaptive behavior.
- Remaining interpretation limitations.

### Native results

- Baseline versus candidate.
- Objective correctness counts.
- Primary context intelligence scores.
- Secondary conversational scores.
- Representative actual response comparisons.
- Multi-turn results.
- Seed sensitivity.
- Fresh qualification results.

### Runtime

- Input and generated tokens.
- Context preparation overhead.
- Prefix reuse.
- Latency.
- Throughput.
- Memory implications.
- Speech compatibility.

### Rejected mechanisms

- Actual implementation attempted.
- Production code affected.
- Reason for rejection.
- Confirmed technical limitation.
- Whether a materially different approach remains plausible.

### Continuation

- Final production commit.
- Final application tree.
- Working-tree status.
- Unrelated changes preserved.
- Remaining blockers.
- Recommended concrete implementation targets for 7S7D-B.

Do not describe test-only changes as production intelligence improvements.

## DA.15 — Final verdict

Use:

- PASS.
- PASS WITH LIMITATIONS.
- ISSUES.
- IN PROGRESS, if interrupted.

Explicitly answer:

1. What actual production files changed?
2. Was genuine adaptive context implemented?
3. Which mechanisms were adopted?
4. Did speaker ownership improve?
5. Did correction handling improve?
6. Did context understanding improve?
7. Did multi-turn continuity improve?
8. Did natural conversation improve as a secondary outcome?
9. Were reliability and runtime contracts preserved?
10. What remains for 7S7D-B?

A successful phase may consist of independently qualified production context improvements even if the broader 8/10 conversational target remains unmet.

Do not require every experimental mechanism to succeed.

Do not force production adoption when native evidence demonstrates a material regression.

Do not report a research-only outcome as completed production implementation.

## DA.16 — Subsequent roadmap

The remaining planned phases are:

### 7S7D-B — Adaptive prompting and response generation

Target:

- Genuine adaptive instruction composition within L1.
- Model-native response generation.
- Character fidelity.
- Personality.
- Initiative.
- Social judgment.
- Response calibration.
- Naturalness.
- Humor.
- Spontaneity.
- Reduced assistant-like behavior.

Recover and potentially exceed the beneficial conversational qualities demonstrated by the historical Grounded candidate.

Use the qualified adaptive context foundation from 7S7D-A.

### 7S7D-C — Combined adaptive intelligence optimization

Integrate independently qualified context and response-generation mechanisms.

Evaluate combined conversational quality, multi-turn consistency, seed sensitivity and reliability.

### Later phases

- 7S7E: Remaining direct natural conversation and character intelligence improvements.
- 7S7F: Integrated L1/L2/L3 intelligence qualification.
- 7S9A: Speech quality, cadence, prosody and early onset.
- 7S9B: Speech runtime optimization.
- 7S9C: Integrated runtime qualification and endurance.
- Phase 10: Production readiness.
- V1.0: Production release.

7S8H-B remains deferred unless a demonstrated runtime requirement justifies reopening it.

Fine-tuning and model training remain outside the current roadmap.

Do not automatically start another phase.

## Begin execution

Immediately create the persistent restart documentation, reconcile the current production state, identify the first concrete production context implementation target and begin implementation.

Reuse the substantial existing evidence from 7S7C-B.

Do not spend another session rediscovering established limitations.

The objective is to leave Akane with independently verified production context intelligence improvements that provide a stronger foundation for natural conversation.