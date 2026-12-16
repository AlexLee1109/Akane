# What actually runs at 863dfbcb

Use [inventory](inventory.tsv) as the adjacency list, joined by path to [owners](owners.md). [Imports](imports.tsv) expands each bound name including relative, function-local, conditional and re-export imports. “Uses” adds prompt resources and static load/consumption. Indirect users are reverse transitive closure less self and direct users. Direct test and script columns indicate static consumers across both trees, not coverage. Package initialization happens implicitly. Empty or docstring packages are roots by this convention. UI files are also served by the asset handler. No dynamically constructed Python module importer found in app. Deferred imports include optional native, semantic, HTTP and popup libraries. Dynamic resources, registrations and control flow follow.

```mermaid
flowchart TD
 main[app.__main__] --> cfg[core.config]
 main --> popup[ui.popup / WindowApi]
 main --> server[companion.server]
 old[app.server APP] --> server
 popup --> server
 popup --> web[static index and scripts]
 web -->|bridge or HTTP| server
 server --> adapter[NextCompanion]
 adapter --> host[ConversationHost]
 cli[ai.__main__] --> terminal --> host
 host --> L1[InteractionModel / context / decisions]
 host --> scheduler[InferenceScheduler per owner]
 host --> L3[ContextAssembler and JSON stores]
 host --> auto[AutomaticContextManager / Compactor] --> scheduler
 scheduler -->|handoff callback| adapter
 scheduler --> detached[DetachedExecutor] --> worker[NativeBackgroundExecutor]
 detached --> L3
 worker -->|borrow| scheduler
 scheduler --> lazy[LazyL2] -->|guarded factory| native[NativeModel]
 L1 --> native
 adapter --> native
 adapter --> remote[RemoteL2] -->|optional HTTP| service[remote_worker]
 service --> worker
 cfg --> remote
 migration[migrate_storage] --> adapter
```

Arrows include calls. Python imports alone yield 238 unique ordered module pairs. Two nontrivial strongly connected components with local and annotation imports included. The contracts → context_contracts → compaction_contracts/contracts loop includes TYPE_CHECKING at contracts:13. The runtime store loop is json_store → task_findings, memory and compaction on delivery/deletion, each back to JSON primitives. Compaction also loads segments which imports compaction and summary_data imports json_store. No need to generalize all stores. Factor file primitives below them, move coordinated deletes and commits to a profile transaction owner and keep one lock. Config imports the remote execution module for URL/token validation. Migration imports the adapter for profile identity. Reasoning and memory import conversation cancellation. The native renderer reaches back into conversation policy. These are the main reverse edges. contracts.__all__ intentionally forwards cancellation, event and attribution names. app.server exports the real implementation. No whole non-initializer module lacks a production consumer or explicit command. A protocol import can keep a test-only concrete class in the tree.

**Run-time callbacks.** FastAPI decorators register routes, middleware, exception mappings and lifespan. Webview exposes WindowApi by name. PopupApp attaches closing/moved/resized, Cocoa mouse monitors and startup callback, then schedules cleanup. JS DOM and pywebview events drive state fetch, subtitle frames, send/cancel, settings and proposal review. Adapter injects context validator, guarded foreground, handoff, reclaim predicate, pair health, load, abort and delivery callbacks. Host installs archive/withdraw operations per reservation. Scheduler lazily starts a dispatch thread. Recall Timer and automatic maintenance are separate from result polling. Native load progress, checkpoint and sampling stop callbacks observe the operation token. See [lifecycle](native.md).

## Entrances and transport

- Production `python -m app [popup|server]` selects argv[1] or SETTINGS.app_mode, rejects unknown modes. Server calls companion.server.serve → BackgroundServer loopback socket → _Server uvicorn → FastAPI lifespan start/close via to_thread. Popup imports webview, PopupApp._ensure_server probes health then starts serve_in_thread if appropriate, loads file:// static HTML with query parameters, passes WindowApi to create_window. It shuts down only its owned server. Compatibility `python -m app.companion.server`, `python -m app.server`, and ASGI `app.server:APP` share handlers. The latter module eagerly calls create_app and direct execution then calls serve again. Extra app construction does not itself load weights. Local start/stop shell scripts launch or identify -m app processes. Preserve command spelling.
- pyproject has one script, akane-next = app.ai.__main__:main. Neither PATH nor .venv/bin had it installed. `python -m app.ai` and --help exercised. Its printed initial Qwen target is a diagnostic label. No weights loaded. Explicit chat requires --model, defaults 4096/256, optional paired --data-dir/--profile plus --session. Uses one NativeModel, one scheduler, synchronous delegation and optional store. Boolean auto override and union/mode-first/intent-only protocols, session switch, manual submit/status/show/cancel/attach/unattach, maintenance and delegation controls are live terminal surfaces. sessions and delete-session are maintenance with explicit profile/store and session for deletion. Preserve until a CLI retirement decision.
- `python -m app.companion.migrate_storage` is documented offline legacy relocation. No automatic run. `python -m app.ai.background.remote_worker` is optional, separately hosted Qwen. Requires --model and AKANE_L2_WORKER_TOKEN. Defaults 2048, 127.0.0.1:8099, 20s. Paired TLS files required off loopback. Guarded open, real startup finding, authenticated /v1/health and /v1/finding, digest/ID replay cache, disconnect cancellation, close on exit. No profile store. Do not test-start casually.
- /health reports 200 when foreground ready else 503 and checks remote status if configured. /api routes enforce local host, origin, configured token and local-owner aliases, bounded JSON, specific task lookup denials and mapped errors. Preserve same-origin and special header for GET/POST /api/runtime-settings, response no-store and bridge restrictions. GET /api/state returns version, turns if requested, pending commit and task capability. POST /api/session selects/reopens. GET /api/context exposes optional assembly status.
- POST /api/chat/stream reserves a scoped request, runs run_turn on a thread and delivers newline JSON via queue, with terminal events, replay, retry_input and disconnect cancellation. /api/chat awaits one response. /api/chat/cancel binds request or generation and session. /api/chat/retry-commit retries persistence only. Keep nonstream send_command fallback. Popup stream worker translates events into JS, while browser fetch parses them directly. app.js tracks draft and generation, BackgroundTasks filters epochs and versions, subtitles buffers visible deltas. Automatic continuation arrives via changed state. No live Cocoa or accessibility inference from Node tests.
- /api/background POST manual and GET by job, action POST and detach → submit_job/job/unattach → host selection and pin. Separate GET /api/tasks and /api/tasks/{task_id}, POST cancel use scoped detached IDs. GET /api/memory joins evidence, facts/text aliases, proposals and last 12 user rows. POST/PATCH/DELETE edit facts or clear them. Proposal count, stage, approve and reject use /api/memory/proposals and children. reset(session,forget) in adapter recreates an incarnation and optionally clears facts. Tracked chat_result dispatches exact /clear and /reset_chat to reset, /forget_me also clears approved records. No tracked whole-store reset route. Never substitute DELETE /api/memory for a full purge.
- _Server.handle_exit, BackgroundServer.shutdown, popup closing and finally converge on shutdown. Manual endpoints, context and selection APIs without an obvious JS button are still externally callable. Development evaluators and obsolete shell process patterns confer no app authority.

## Conversation and the adjacency defect

Adapter reserve checks readiness, draft, support and pending generation, then run_turn consumes host.stream. Host obtains current snapshot via ContextAssembler and takes foreground lease. InteractionModel.stream owns one generation, choosing snapshot over RecentDialogue (eight turns, transient fallback for stateless chat). It joins packaged character.md and conversation.md with a defined whitespace boundary. _assemble owns mode-specific guidance and routes explicit selection to prepare_selected, automatic to prepare_automatic, remaining plain/attachment and continuation cases to its local fitting loop. Selected fits compare baseline, summary, memory and combined costs and reject an impossible selection. Automatic fits trim grouped optional sources against real token counts. Preserve pending origin suppression, mandatory task, evidence and later correction on synthesis. Legacy-named assembly still handles real delivery. Session-scoped prefix reuse requires exact IDs, mode eligibility and matching owner. Failed passes discard reuse.

ChatMessage → native.prepare asdict → Gemma sidecars and escaped untrusted data → embedded Jinja → PreparedPrompt text/tokens/stops/reserves. No-op scope, explicit editor observation, repeated task and latest_user_quote have different frame rules. _interaction selects spoken when automatic and supported, intent-only fallback, union when disabled. _sample_spoken masks the native choice and separator, releases the constraint for R, ends on D. SpokenReplyBody handles leading protocol debris. Direct deltas are public. ReplyDelegated is control. On asynchronous D the host requests a separate buffered acknowledgment. Spoken includes the full identity and accepted_request_quote. The nonspoken Gemma fallback separately caches a character-only acknowledgment prompt. Keep those different inputs. A later continuation uses the last real user quote, skips creating an invented input, and buffers to successful commit. Editor outcomes come from scoped adapter evidence, never a model write. Preserve status truth testing despite known false claims.

**Cause verified.** context.py:381 passes distinct role/text rows. gemma.py appends ordinary messages unchanged. Direct embedded formatter and NativeModel.prepare returned identical prompts for system Fixture, user One, assistant “Got it.”, assistant “With care.”, user Two. Template flags continue_same_model_turn and continues_into_next suppress the intervening boundary. One model frame contained “Got it.With care.” (33 total tokens). A single input assistant row with two interior newlines preserved both (34 tokens). Vocabulary-only script below. No transcript mutation, UI concatenation or established causal link to scarf behavior.

```python
from scripts.evaluate_step7s5b import vocabulary
from app.ai.conversation.model import ChatMessage
with vocabulary("L1") as m:
    rows = [ChatMessage(r, t) for r, t in zip(
        ["system", "user", "assistant", "assistant", "user"],
        ["Fixture", "One", "Got it.", "With care.", "Two"])]
    for trial in (rows, rows[:2]+[ChatMessage("assistant","Got it.\n\nWith care.")]+rows[-1:]):
        p = m.prepare(tuple(trial), max_tokens=256)
        raw = m._formatter.args[0](messages=[dict(role=x.role, content=x.content) for x in trial],
                                   enable_thinking=False)
        print(repr(p.text), p.text == raw.prompt, len(p.tokens))
```

**7S6C.** Add a rendering-only regression on reopened assistant continuations. Join runs of actual adjacent public assistant contents after per-entry escaping with an internal paragraph boundary before Jinja. Never coalesce the stored identities, synthetic empty sidecar/tool frames, control prefill or attribution. Test 2/3 entries, quoted markers, whitespace, empty/cancelled replies, tight 384 reserve and normal frame byte parity. Count the resulting tokens before selection. Keep separate from mechanical moves.

**Simplify.** One conversation renderer per carrier. Share construction of dialogue rows and fit observations, leaving each selection policy explicit. Avoid recursive asdict for two scalar fields only after byte comparison. Distinct trials need retokenization, including Qwen vs Gemma. Only reuse identical renders within the same fit, avoid persistent prompt caches. Compare ordinary/full, background-free and summary variants before merging. Route choice, public stream and commit acknowledgment have distinct visibility. Retain the separate events, drop any redundant post-generation string building only after confirming partial-output cancellation and diagnostics.

## Reasoning, in execution order

| Stage | Current owner, transition and reason to keep the boundary |
| --- | --- |
| 1 authorize | host:473 checks active profile, session, revision, token, scope and sole u0. Production spoken uses exact request.text. Enforce token/character limits, optional earlier support only local async, curated reasoning context. _acknowledge replaces synchronous delivery fields with detached epoch, source turn, digest and ordered source IDs. DelegationRequest validates metadata-only anchor. |
| 2 reserve | scheduler.submit_background indexes by job and (profile, request), enforces queue and retained capacity, installs commit and withdrawal callbacks. RESERVED invisible to normal task selection. |
| 3 persist | host:850,1097 buffers completed acknowledgment, writes matched user/reply. Confirm ambiguous append before retry, keep uncertain admission separate. Abandonment discards unused reservation. |
| 4 dispatch | _publish_admission → publish_reserved after confirmation. Queue deadline independent of compute deadline. Pending foreground and maintenance priority matter. |
| 5–7 park, admit, load | scheduler:698 marks active under condition. Outside it calls adapter lease, checks holders and policy then parks foreground on sequential path. DetachedExecutor checks committed_origin. NativeBackgroundExecutor requires owner and borrows LazyL2, whose callback drives guarded Qwen construction. See native map. |
| 8 fit | worker validates current source and rechecks context against store after potential load. _fit_automatic_finding budgets whole optional evidence groups with real Qwen template and required private/final room. |
| 9–11 private, structured, validate | NativeModel._sample_reasoning isolates private tokens, transitions to grammar. Executor requires stop, bounded JSON and validated text. DetachedExecutor verifies IDs, one finding, required source prefix and authorized ordered subset and rechecks origin. |
| 12–13 release, restore | Exit handoff before _finish. Release failure blocks safe reuse. Restoration attempt may fail separately. A successful sample does not mean ready. |
| 14–15 archive, publish | scheduler:579 under condition resolves cancellation/deadline, calls DetachedExecutor.commit_finding with fresh validation and L3 archive before COMPLETED. Failure withholds payload. Finalizer clears active and records release. |
| 16 pin | _deliver_ready recovers eligible sessions, polls when foreground idle, rechecks creation time. scoped_task checks profile, detached epoch, conversation and incarnation. Host _pin_delivery binds task, target and unique pin. |
| 17 deliver | Automatic deliver_continuation requires a complete assistant-only result. Manual use_task selection instead commits an exchange through _commit_delivery. Revalidate after generation. |
| 18 consume | Store verifies under lock and records target in same publication as visible text. Confirm ambiguous write. Only then consume scheduler result and release pin. On failure unpin or retain pending commit for explicit retry. Restart restores eligible receipts, never re-executes historical tasks. |
| 19 cancel | Scheduler pending removal versus signal to active worker versus withdrawal of ready result. Preserve first cause, pin arbitration, generation ID, ownership, no stale publication. Foreground can preempt delivery precommit. |
| 20 stop | Adapter begins shutdown, stops accepting, signals and drains, host stops maintenance, joins schedulers and releases owners as in native map. |

Keep synchronous host:798 wait/validate/pin/final path for configured or terminal callers. Manual work is explicitly submitted and attached. Remote path has a smaller evidence envelope. A single new “task manager” would duplicate scheduler state. Move receipt/status derivation to reasoning using one precedence rule with client-specific details. Keep scheduler's live job, immutable result, durable receipt and UI projection separate. Test queued, aborting, consumed, invalidated and post-epoch views before removing conversions.
