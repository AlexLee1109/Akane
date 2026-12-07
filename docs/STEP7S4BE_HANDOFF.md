# Phase 7S4B/E · Automatic finding delivery and compact status

December 7, 2026

**Verdict · PASS.** The application delivered, persisted and recovered assistant-only findings in the focused checks. The configured Qwen and Gemma models completed one guarded sequential journey using a controlled routing signal. Native automatic routing and concurrent qualification remain separate.

## Baseline and failure paths

- The existing detached worker validated and archived completed results, and explicit delivery already pinned a result to its original task, profile and session. The popup's timer and claim map initiated automatic delivery by sending a hidden synthetic user message through that explicit API. Closing the popup stopped that scheduling path.
- The paired transcript schema required a user and assistant record per exchange. The hidden turn could therefore reach persistent history, influence subsequent context, and count as a new user exchange.
- The compact indicator already had backend execution telemetry and task versions. It mixed those with a frontend delivery state machine, labeled prefill as thinking, and exposed controls for cancellation and delivery retries. The polling test expected polling to stop on a ready receipt while the implementation kept observing it.

## Changes

- The companion selects ready detached results from the existing scheduler. It waits for idle Gemma, uses the scoped finding pin and existing synthesis mode, and yields to an incoming user turn before that turn is admitted. Pending work can be delivered to its original session even while another session is selected. The frontend only observes the result.
- The session file stores one assistant continuation per task alongside paired exchanges. It publishes the response and durable consumption marker together through the existing profile lock and atomic JSON writer. The UI observes a new history version without changing exchange revisions, acknowledged source hashes or compaction indexing. Failed synthesis keeps the validated archive recoverable. An uncertain write checks its durable marker before the scheduler consumes the result.
- Gemma uses the latest real user statement for context and corrections, and receives the original task and fallible finding as attributed evidence. The delivery requires one synthesis pass. No user message is added for delivery.
- The compact status reflects preparing, reasoning, writing, waiting, or replying when the backend supports that state. It retries temporary polling failures with bounded backoff, rejects older task versions, and removes the synthetic sender and obsolete controls. Failure details explain the next useful action. Existing internal cancellation and explicit task-selection transport remain available for compatible callers.
- The checkpoint includes the foreground-priority and live telemetry work already present in the starting tree. It retains the guarded memory limits, flattened store, separate runtime preferences, model settings and sampling budgets.

## Verification

| Check | Result |
| --- | --- |
| Focused worktree Python suite | 266 passed and 37 subtests passed. It covered controlled delegation, idle and busy delivery, preemption by a newer user turn, restart, failure recovery, uncertain writes, stale and cross-session results, and foreground memory priority. One baseline character-text assertion was excluded because the existing worktree had changed that text. |
| Worktree frontend suite | 3 passed. Included backend-observed status transitions, a draft-preservation check, polling recovery and healthy polls beyond 85 iterations. |
| Exported staged checkpoint | 13 Python and 2 frontend tests passed. Syntax and diff checks passed. |
| Native Gemma with archived fixture | The actual Gemma GGUF consumed a controlled archive and wrote one assistant continuation. The reopened store had no pending copy. Qwen stayed unloaded for this check. |
| Both actual models, isolated profile | The existing protected sequential mode used a controlled routing signal. Gemma generated the acknowledgment, Qwen used approved L3 context, and Gemma delivered the archived finding automatically. The task reported nine kits and red ahead by one. Both quantities survived synthesis. Reopening preserved the same assistant continuation and did not recover it as pending. |

The Qwen run prepared 322 input tokens, sampled 1,046 tokens, and reported 22 completion tokens with a normal stop in about 53.4 seconds. The Mac reported normal pressure at preflight with a 14,266,793,984-byte VM pool. Resource checks and model configurations stayed in force. Native logs for the isolated runs are in `/private/tmp/akane-7s4be-native/`.

## Checkpoint scope and continuation

The checkpoint changes 19 production files at **+613/−279** and adds three test files at **+335/−0**, excluding this handoff. The scoped files are `app/ai/background/{contracts,l2_memory,residency,scheduler}.py`, `app/ai/continuity/{context,json_store,task_findings}.py`, `app/ai/{contracts,host}.py`, `app/ai/conversation/{context,gemma,interaction}.py`, `app/companion/{next_adapter,server}.py`, `app/ui/popup.py`, `app/ui/static/{app,background-tasks}.js`, `app/ui/static/{index.html,styles.css}`, and `app/tests/{test_automatic_delivery.cjs,test_automatic_finding_delivery.py,test_background_task_polling.cjs}`. Legacy worker-only and selected-finding fixtures in the local untracked test suite hold automatic delivery off so they can continue exercising the compatibility path independently.

Continue at 7S4C/D for native concurrent execution and synthesis. The controlled sequential run verifies the actual-model pipeline, while automatic-routing quality stays deferred to 7S5A and the integrated production qualification stays with 7S4F. Delivery errors preserve the finding for a later reopen instead of forcing repeated inference during the same session. Existing historical synthetic control records remain in storage for continuity and are hidden in the popup.
