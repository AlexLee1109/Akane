# 7S6C progress · 15 December 2026

## Entry

Main +18, empty index at 5de59b0e9111ba8e291c8722bce46e5b9f250e1f, direct child of 0cfe3ce606020271095f880c4ab1a534fac2bc32. App tree 7620ca3ffc19bd7688a81e38ac9abe74e8233e0f. Read the A and B handoffs, B progress, A plan, owners, candidates, boundaries, execution, native, verification, application and STEP7S5_ISSUES from disk and verified against HEAD. B decisions unchanged.

Git status, rev-parse, diff --cached, diff --numstat, diff --binary and ls-files --others --exclude-standard matched B. Saved the diff (SHA-1 955e5fe418643d1a86d0cc6651da90c2a1f74416) and 6,330 untracked paths outside the repo. Nine user edits (+501/−139) in conversation/native.py, companion/{next_adapter,server}.py, ui/{assets,popup}.py and ui/static/{app.js,index.html,runtime-settings.js,styles.css}. Recorded checksums of memory_reset.py and five ignored appearance assets. No private stores or secrets in tests. Separate reset, forgetting, UI and distribution issues remain unqualified.

Use a tracked export, workspace interpreter and B overlay procedure. First freeze resources and L1 inputs before C1.

## C1 freeze at 5de59b0e

Before production edits ran `python - < docs/step7s6c/freeze.py` twice in the linked archive. [Frozen results](step7s6c/baseline.txt) identical. First four rows give byte count, LF count, trailing whitespace, SHA-256, Gemma token count and token digest. Remaining cases give reserve, input count and SHA-256 of assembled messages, rendered bytes, token IDs and stops. The last two rows preserve the defective frame, token sequence, stops and template flags. Synthetic temporary stores use resolved roots.

Original app/ai/{character,conversation}.md at B are the exact byte archive. UTF-8, LF, no trailing spaces, one terminal LF each. importlib.resources on app.ai, setuptools package-data on app.ai. Character first, rstrip, two LF, conversation lstrip. Joined SHA-256 equals InteractionModel.prompt_revision. Consumers include full L1, isolated character acknowledgment, diagnostics, CLI, application and evaluation fixtures. No independent public path guarantee found. Frozen instructions 499 tokens, routing 136. Three decision aliases verified identical by object identity. Next migrate packaged resources and file readers, then verify wheel, archive and focus.

## C1 resource move

Moved both files intact under app/ai/conversation, anchored character.py to its own package, updated pyproject package data, interaction diagnostics and evaluate_step7s5a1. Migrated local historical path readers and resource assertions in place, kept recorded digests strict. Workspace-only files remain untracked. Before retiring old paths compared the migrated export and installed wheel with B from an unrelated directory. Checked actual module paths, raw bytes and prompt_revision. Built offline using a disposable builder with setuptools 84.2.1, wheel 0.48.0, packaging 26.4 and `pip wheel --no-index --no-build-isolation --no-deps .`, installed via `pip install --no-index --no-deps --target`. CLI diagnostic, --help and companion construction (26 routes) passed. Frozen output matched. Linked overlay `python -m pytest -q -rs tests/test_character.py tests/test_prompt_diagnostics.py tests/test_gemma_native.py tests/test_decision_calibration.py tests/test_startup.py` passed 51 +22 subtests. Next check committed archive and consolidate C2.

## C2 assembly from 1515493

Verified committed C1 Git archive and its installed wheel again. In interaction.py one source read per resource now supplies identity and character-only acknowledgment. Diagnostics still independently check live package hashes. ChatMessage is a frozen value with no hooks, validation, state, logging or authority. Construct the cached mode pair only where it is consumed. Combined equivalent final finding guidance branches. The constructor probe fell from four to two direct ChatMessage calls for spoken (plus quote), two for intent-only with cache reuse. Both kept 64 tokens. Full freeze matched. Overlay pytest -q -rs tests/test_character.py tests/test_prompt_diagnostics.py tests/test_gemma_native.py tests/test_async_delegation.py tests/test_automatic_finding_delivery.py tests/test_conversation_style_evaluation.py passed 92 +25. Next consolidate schema and guidance selection.

## C2 routing from f3805f2

decisions.json_protocol selects paired structured guidance and schema. interaction consumes the pair and no longer overrides Gemma with identical text. Removed GEMMA_INTENT_ONLY_TECHNICAL and INTENT_ONLY_FINAL_TECHNICAL, the task-status alias and unused capabilities re-export. Kept INTENT_ONLY_FINAL_SCHEMA for historical direct imports including docs/step7b-planning/conversation_ab.py and local evaluators. No current production read. Kept _GEMMA_RUNTIME_FACT for the instruction patch harness. Migrated G.2/G.5 and tracked async, independent and duplex fixtures. Updated local 7B5 patch target, 7B11 measurement and Gemma test. Preserved the archived promoted runner at its historical revision. Patched selection probe and complete freeze passed. No spoken decoder or mask change. Overlay pytest -q -rs tests/test_decisions.py tests/test_mode_first.py tests/test_intent_only.py tests/test_gemma_native.py tests/test_routing_marker_leakage.py tests/test_autodelegation.py tests/test_async_delegation.py tests/test_independent_runtime.py tests/test_lazy_duplex.py tests/test_step7s5g5.py passed 221 +266. Next transfer transient history and fit policies.

## C2 dialogue and context from defbaf1

Moved RecentDialogue into interaction.py, removed recent.py, migrated local startup and manifest readers. Transient fallback and snapshot precedence unchanged. Moved the nonprojection and continuation fitter to context.prepare_snapshot alongside selected and automatic fitting. _dialogue encodes shared row order once. Diagnostics identify the moved fitter. Interaction keeps protocol, quote, control, event and error handling. Preserved attachment accounting, correction protection and independent L3 projections. No host or persistence edits. Full freeze matched. Overlay pytest -q -rs tests/test_interaction.py tests/test_budget_and_recent.py tests/test_session_resume.py tests/test_startup.py tests/test_context_integration.py tests/test_automatic_context.py tests/test_result_handoff.py tests/test_late_delivery.py tests/test_automatic_finding_delivery.py tests/test_prompt_diagnostics.py tests/test_step7s5g3.py passed 195 +6. Next reproduce the B defect on a reopened receipt, change Gemma rendering only and qualify it.

## C3 reproduction at 7840bbb

On the linked B archive ran `python - < docs/step7s6c/reopen.py`. [Stored delivery](step7s6c/reopen-before.txt) came from the reopened snapshot including the separate continuation. The plain transcript holds exchange pairs only. Revision stayed 1, the acknowledgment and delivered reply had distinct IDs and recovery found no pending result. The template marks the first assistant as continuing into the next and the second as continuing the same model turn. A direct Jinja probe stripped two LF at the start of row two. An interior paragraph boundary survived and added one token in the frozen ordinary fixture. Next fix only the render copy after escaping, before tokenization.

## C3 correction from 7840bbb

Changed gemma.py only in production. Escape each historical entry before combining adjacent public assistant content with two interior LF in the render copy. Skip empty pieces and exclude tool frames. Include separator in the policy fingerprint. Added test_step7s6c. Red on B-style rendering at token index 19, green after correction. [Ordinary](step7s6c/adjacent-after.txt) 33 → 34, [reopened](step7s6c/reopen-after.txt) 32 → 33. Only token 108 added. Frozen nonadjacent rows unchanged. Verified 3712 +384 fits, one extra token refits. Overlay pytest -q -rs tests/test_step7s6c.py tests/test_gemma_native.py tests/test_prompt_diagnostics.py tests/test_session_resume.py tests/test_automatic_finding_delivery.py tests/test_routing_marker_leakage.py tests/test_step7s5g3.py passed 70 +187. Next run final suites and guarded Gemma check.

## Final qualification at 21174c8

Clean Git archive without models passed 248 +215, seven existing vocabulary skips and one new skip. Node --test tests/*.cjs passed 16/16. Rebuilt and separately installed final wheel. Raw resources and joined revision matched at all three origins. Model-free CLI, help and server construction still passed.

Linked clean 256 +215. The first overlay run passed 993 +464 with one stale patch target in local evaluate_instruction_consolidation. Migrated its patch to character.load_character only and corrected remaining dynamic Markdown paths and inventory globs. Focused test_instruction_consolidation passed 3. Full overlay retry passed 994 +464. Used python -m pytest -q -rs tests in each export with ephemeral loopback. Compared --collect-only -q tests against B. Both old ID sets are strict subsets with exactly two additions, gap unchanged at 738. The 134 normalized records show 19 L1 token count changes only. G.3 passed 9. Next verify weighted behavior and isolate the token deltas.

Ran `python -u - < docs/step7s6c/smoke.py` once in the linked archive with macOS holder and resource checks. [Gemma results](step7s6c/weighted.txt) show admission, four direct responses, one native delegation with exact authorization and acknowledgment, and clean release. The historical finding was synthetic. Scheduler paused and work cancelled before dispatch. No Qwen weights loaded.

## Reference and complexity checks · completed 16 December 2026

Used the [A commands](step7s6a/commands.md) in the linked C archive. Ran `AKANE_NEXT_L2_CONCURRENT=false python -m scripts.evaluate_step7s5{b,d,f}` separately for each suffix and `python -m pytest -qs tests/test_step7s5g3.py`. Compared ordered JSON arrays with only top-level *_ms fields omitted. First checked the B arrays against the [original G.6 hashes](STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md). Those references remain unchanged.

| Suite | Equal rows / total | C SHA-256 observed, for diagnosis |
| --- | ---: | --- |
| B | 46/46 | `9718cddcac0986831478ef0c17b906d5ffbd6d41d811264793b58d725c11b495` |
| D | 20/38 | `87520a80e85c69203f2331b84876d506e8c1a44f5ed3c0bb5ff2e6780cc4790d` |
| F | 49/50 | `f45b036c88ba308f26a387b8193d8220e01017e9d62162898ba1fbfedef19552` |

All 134 matched on every field except 19 L1 token counts. From C run `python - "$B_ARCHIVE" < docs/step7s6c/compare.py` with B_ARCHIVE pointing to an extracted 5de59b0e. The [paired replay](step7s6c/paired.txt) used the same requests, B instructions and real Gemma vocabulary. Columns are suite, split, case, previous tokens, final tokens, inserted boundaries. Checked each against the recorded counts. All 67 L1 cases retained message contents and order, source bindings, reserves and stops. Exactly one 108 per inserted boundary. D adds 1 in 15 cases, 3 in distractors and 97 each in large and large miss (96 seeded parcel deliveries plus one). F local adds 1. The other 115 records, including all 67 L2 rows, match exactly.

G.3 reopened bindings 6/5, occurrences [1,1,1,1] each. Inputs 1386/493/1542 and 1361/500/1527 with variable identifiers. Retry state counts 1,1,2,1,0,0. Withdrawn and consumed include a contiguous acknowledgment and reply, each up one token from B.

Repeated [A inventory rules](step7s6a/baseline.md) on B and C exports. 59 → 58 Python files, 14,962 → 14,974 lines. 67 → 66 source files, 18,976 → 18,988 lines, 17,058 → 17,066 nonblank. 143 classes, 204 → 207 functions, 448 methods. 237 → 235 internal edges. Both retired edges involved recent.py. See [handoff](STEP7S6C_CONVERSATION_SIMPLIFICATION_HANDOFF.md) for scope and acceptance.

## Resume and closure

Resumed at main +23, 21174c89, empty index. Compared all 110 tracked app, test, script and pyproject paths in each export with their respective Git blobs. Verified the tested C overlay against the same production files and local readers. Matched focused and full logs, freeze files, paired replay, smoke code and results, wheel members and installed resources. No inference repeated. Verified unchanged original diff, untracked path set excluding C evidence and helper/appearance checksums. The [workspace patch](step7s6c/workspace.patch) records only the actual edits to 23 untracked development scripts and four untracked tests. Already applied locally. Verified with `git apply --reverse --check --unidiff-zero docs/step7s6c/workspace.patch`. No historical file was added wholesale.

C1 15154933 → C2 assembly f3805f2d → routing defbaf1f → context 7840bbb7 → C3 21174c89 → documentation closure. Stop at C. If D is separately authorized, verify tree 690a28ffe49d6e7b5ad2f0e05ae136b9a0948c77 and begin the D1 consumer inventory.
