# Implementation map and proposed tree

Proposal only. Each existing path below joins [inventory](inventory.tsv) for symbols, imports, direct and indirect users and test modules. Paths relative to app, .py implied for Python in the tree. A directory line groups files, not an additional module. Same name means move only if directory changes. State, interfaces and required model differences follow. Unless specified, a file owns no durable state or native handle. Test names abbreviate tests/test_*.py or the Node modules in [verification](verification.md). Carry direct and indirect suites with each destination.

```text
app/
  __init__  __main__  config  server  session  migrate_storage
  ai/
    __init__  __main__  terminal  host  contracts  diagnostics
    conversation/
      __init__  character.md  conversation.md  instructions
      dialogue  context  routing  events
    reasoning/
      __init__  tasks  scheduler  worker  findings  remote  remote_worker
    memory/
      __init__  files  storage  approved  records  context  projection
      retrieval  semantic  summaries  segments  summary_data  findings  maintenance
    inference/
      __init__  model  generation  gguf  gemma  qwen  resources  residency  cancellation
  ui/
    assets  popup  bridge
    static/
      index.html  styles.css  app.js  memory.js  background-tasks.js
      runtime-settings.js  subtitles.js  akane.icns
data/  models/  runtime/  secrets/
README.md  pyproject.toml  .gitignore
```

Use existing package conventions. No extra service layer. ui remains a sibling of ai. Application session is the existing local request and replay boundary stripped of inference internals. Split popup bridge from native windows, and editor JS from the general script, only with intact callers. Keep public names where valuable. If backwards compatibility requires an old command, preserve a deliberately time-limited launcher until transition criteria in the plan. Local UI work is a separate input to G, not assumed merged.

```mermaid
flowchart TD
 launch[main] --> config
 launch --> popup[ui.popup and bridge] -->|HTTP or owned thread| server
 launch --> server
 server --> session
 session --> host
 session --> config
 session --> owners[inference.residency]
 terminal --> host
 host --> conversation
 host --> reasoning
 host --> memory
 host --> maintenance[memory.maintenance]
 maintenance --> reasoning
 maintenance --> memory
 reasoning --> inference
 conversation --> inference
 owners --> inference
 config --> gguf[inference.gguf]
 config --> files[memory.files]
 memory --> files
 reasoning --> records[immutable shared records and cancellation]
 conversation --> records
 memory --> records
```

Composition supplies the existing guard, archive and validation callbacks. Lower layers must not import launchers or host. Keep pure policy and contract dependencies accessible without loading the native binding, Cocoa or FastAPI. Memory core reads shared evidence records, never the scheduler. Maintenance combines validated capture with scheduler operations. Reasoning can use pure summary shapes/codecs, without importing maintenance. Settings imports only transport validation, header and file functions. Native family code must not import dialogue policy, take explicit guidance/markers where needed. Compare runtime import components again after each extraction.

## Application and surfaces

| Existing | Disposition and destination | Responsibility, interface, dependencies and checks |
| --- | --- | --- |
| __init__.py | Retain | Import anchor only. startup |
| __main__.py | Retain | main → config + lazy popup/server dispatch. startup, diagnostic smoke |
| core/config.py | Simplify → config | Settings, load_settings, preference paths and active resolution. Use files, gguf and remote validation. config, independent_runtime |
| core/gguf.py | Move → ai/inference/gguf | gguf_architecture, bounded preflight without weights. config |
| server.py | Consolidate → server | Keep APP, serve and serve_in_thread exports once with handlers. ASGI smoke |
| companion/__init__.py | Delete after G | Docstring only. Safe after last package reference, install and launch check. No import hook. |
| companion/server.py | Consolidate → server | Sole FastAPI routes, middleware, errors, stream_events and uvicorn lifecycle → session and assets. async_delegation, late_delivery, loopback |
| companion/next_adapter.py | Simplify → session, server, ai/host, ai/inference/residency, ai/reasoning/tasks, ai/memory/approved | session owns reserve/run_turn, request IDs, session switching, replay, application active/delivery exclusion, editor observations and shutdown coordination. Expose snapshot and cancel. Server owns JSON projection. Host alone grants work/pins. Move native state transitions to residency, job views to tasks, editor validation to approved. Keep one condition for the existing cross-owner handoff. lazy_duplex, independent_runtime, async_delegation, automatic_finding_delivery |
| companion/migrate_storage.py | Compatibility required → migrate_storage | Offline command, journal/locks and old profile relocation. Resolve identity through config, use memory.files/storage. Synthetic cutover tests required. |
| ai/__init__.py | Retain | No implicit initialization. startup |
| ai/__main__.py | Compatibility required | CLI main → terminal/storage. Keep pyproject target. startup, terminal |
| ai/terminal.py | Simplify → terminal in ai | chat owns diagnostic signal handling, explicit commands and single-runtime cleanup. Reuse execution contracts and host. terminal, session_resume |
| ui/assets.py | Simplify → ui/assets | Route allowlist and lookup for packaged resources. Verify packaged/HTTP case and paths. |
| ui/popup.py | Simplify → ui/popup and ui/bridge | PopupApp window layout, AppKit event and shutdown owner. WindowApi and local HTTP stream belong in bridge with cancellation, settings, no redirects and auth. Live smoke + automatic_delivery |
| ui/static/index.html | Retain | DOM and ordered script/CSS load. automatic_delivery, asset smoke |
| ui/static/styles.css | Investigation required → same | Visual rules and image URLs. Resolve missing references with local design work before pruning. Live smoke |
| ui/static/app.js | Simplify → same and ui/static/memory.js | Composer, version, replay, draft and stream state → bridge/fetch and helpers. Extract editor panel and memoryRequest CRUD/approval UI into memory.js, share established API and escape rules. Node and editor smoke |
| ui/static/background-tasks.js | Retain | BackgroundTasks epoch/version, polling, visible status and stale suppression. background_tasks |
| ui/static/runtime-settings.js | Retain | mountRuntimeSettings and health/route descriptions, preference controls. inference_details |
| ui/static/subtitles.js | Retain | AkaneSubtitles timing, public deltas and completed frames. Node delivery/inference checks and live smoke |

Binary ui/static/akane.icns stays with popup. app/secrets/local_secrets.py.example is configuration guidance only. Move example out of importable code when G establishes the single secrets path. Keep root metadata and align README, discovery, scripts, package assets and ignores.

## Conversation, host and cross-layer records

| Existing | Disposition and destination | Responsibility, interface, dependencies and checks |
| --- | --- | --- |
| ai/host.py | Simplify → ai/host | ConversationHost.stream, exact current authorization, commit uncertainty, admission, pin and cross-layer decisions. Delegate evidence selection to memory/context, task status and construction after authorization to reasoning/tasks, presentation and fitting to conversation. No new manager. async_delegation, late_delivery |
| ai/contracts.py | Simplify → ai/contracts, conversation/events, reasoning/tasks | Keep immutable cross-layer identity, history, evidence, request/result and claim shapes in shared leaf. Move consumer-only status, event and lifecycle records to consumers. contracts, result_handoff, step7s5f |
| ai/provenance.py | Consolidate → ai/contracts | SourceAttribution leaf, single identity representation. Remove reverse events import first. memory, events, step7s5d |
| ai/delegation.py | Consolidate → ai/reasoning/tasks | AuthorizedTask, limits and receipt projection. Host retains check and grant. Avoid second source for automatic config. intent_only, autodelegation |
| ai/prompt_diagnostics.py | Simplify → ai/diagnostics | Request-scoped ContextVar capture, fingerprints and measurement hooks without retaining owners. prompt_diagnostics, G.3 |
| ai/character.md | Move → ai/conversation/character.md | Identity input. Byte preservation and character tests |
| ai/conversation.md | Move → ai/conversation/conversation.md | Conversation guidance input. Character and vocabulary checks |
| ai/conversation/__init__.py | Retain | Package resources anchor. startup |
| ai/conversation/character.py | Simplify → conversation/instructions | Resource reads and exact join plus static conversation guidance from interaction/context. load_l1_prompt, identity hashes. character, gemma_native |
| ai/conversation/interaction.py | Simplify → conversation/dialogue and context | InteractionModel.stream owns transient generation/event state. One fit implementation per policy in context, public stream and acknowledgment mode in dialogue. interaction, automatic_finding_delivery |
| ai/conversation/context.py | Simplify → conversation/context | prepare_selected/automatic plus continuation fit, sidecar payloads and source budgeting → projection and inference.prepare. context_integration, step7s5g3 |
| ai/conversation/decisions.py | Simplify → conversation/routing | Decision schemas, typed decoders, spoken guidance and masking contract. No scheduling authority. decisions, routing_marker_leakage |
| ai/conversation/events.py | Retain → conversation/events | Immutable turn events and internal delegation marker, public delta visibility. events, interaction |
| ai/conversation/recent.py | Consolidate → conversation/dialogue | Keep stateless RecentDialogue fallback and snapshot precedence. budget_and_recent, session_resume |
| ai/conversation/model.py | Consolidate → inference/generation | ChatMessage, PreparedPrompt, DialogueModel and context limits used by both roles. Move diagnostic filename to diagnostic entry. native, native_background |
| ai/conversation/cancellation.py | Move → inference/cancellation | Signal, read token, cause and per-turn owner. No backend import. cancellation, scheduler |
| ai/conversation/gemma.py | Move → inference/gemma | format_gemma, embedded turn checks, role escaping and native spoken handling from native.py. Takes policy inputs, never authorizes. gemma_native, marker and pressure tests |
| ai/conversation/native.py | Simplify → inference/model, generation, gemma, qwen | NativeModel constructor, slot, tokenize, stream and close in model. Metrics in generation. Gemma sampler and Qwen private/final transition in respective modules, borrowed binding only. native, step7s5c, lazy_duplex and weighted milestones |

## Reasoning, inference and memory

Targets relative to app/ai unless qualified.

| Existing | Disposition and destination | Responsibility, interface, dependencies and checks |
| --- | --- | --- |
| ai/background/__init__.py | Move → reasoning/__init__ | Reasoning package, no startup work. startup |
| ai/background/contracts.py | Consolidate → reasoning/tasks and findings | BackgroundJob, BackgroundResult, TaskState, deadline and executor protocol. Finding text validator shared through pure evidence contracts where required by L3. scheduler, step7s5c |
| ai/background/scheduler.py | Simplify → reasoning/scheduler | InferenceScheduler owns queues, lease, publication, pinning, cancellation and shutdown. Remove status formatting, keep condition and active slot together. scheduler, independent_runtime, lazy_duplex |
| ai/background/worker.py | Consolidate → reasoning/tasks and test fixtures | Keep BackgroundIntelligence.execute. No separate production handler after fixture migration. background, scheduler |
| ai/background/native.py | Simplify → reasoning/worker and findings | NativeBackgroundExecutor.execute borrows from scheduler, validates evidence, enforces deadlines. _fit_automatic_finding, grammar and strict decode in findings. native_background, step7s5c |
| ai/detached.py | Consolidate → reasoning/worker, findings and memory/findings | DetachedExecutor worker checks and injected commit hook. validated_finding pure in reasoning, committed_origin under L3. No unconditional duplicate archive write. step7s5f, late_delivery |
| ai/background/l2_memory.py | Move → inference/resources | NativeMemoryPolicy, holders, guarded_l2_load and guard_sequential_work for both roles, macOS counters. lazy_duplex, l2_reserve_evaluation |
| ai/background/residency.py | Consolidate → inference/residency | LazyL2 plus adapter factories/parking/restoration. Own independent handles, lifecycle, cooldown and close. Scheduler borrows. lazy_duplex, independent_runtime |
| ai/background/remote.py | Compatibility required → reasoning/remote | RemoteL2.execute, readiness, versioned wire codecs, URL/token validation, disconnect signals. remote_l2 |
| ai/background/remote_worker.py | Compatibility required → reasoning/remote_worker | Optional service main, authenticated worker, native model and bounded replay cache. remote_l2, service CLI smoke |
| ai/background/compaction.py | Consolidate → memory/maintenance | CompactionExecutor computes candidate only. Co-locate with maintenance request builder in memory/maintenance, using scheduler and inference contracts, never publishing from worker thread. compaction, incremental_compaction |
| ai/automatic.py | Simplify → memory/maintenance | AutomaticContextManager pressure, periodic checks, retry suppression and maintenance commit thread. Calls Compactor, no foreground authority. automatic_context, periodic_context |
| ai/automatic_contracts.py | Consolidate → memory/projection | AutomaticContextPolicy, AutomaticPromptInfo, MaintenanceStatus → context, dialogue, maintenance. automatic_context |
| ai/compaction.py | Consolidate → memory/maintenance | Compactor.start/finish owns scheduling and post-release publish via summaries/segments. Keep concise, move pure computation into summary_data if needed. compaction |
| ai/context_contracts.py | Consolidate → memory/projection | L3Projection, alias mappings, selection status and budgets. Refer to shared records. context_integration |
| ai/continuity/__init__.py | Move → memory/__init__ | Application-owned capability, no data below package. startup |
| ai/continuity/json_store.py | Simplify → memory/files and storage | files owns private descriptors, strict primitives and _publish. storage owns JSONContinuityStore, .lock, profile, session, continuation transactions and coordinated deletes. json_storage, continuity, late_delivery |
| ai/continuity/store.py | Consolidate → memory/storage | Conflict and lookup exceptions, narrow transcript port if still justified. Put shared exceptions in files when needed below storage. continuity |
| ai/continuity/memory.py | Simplify → memory/approved | JSONMemoryStore proposal/review, active records, source checking, redaction and revision. Use files, records and locked profile view. memory, advanced_memory |
| ai/continuity/memory_contracts.py | Move → memory/records | Typed proposal, draft, approval, deletion, record, details and snapshot. Durable codecs stay with approved. memory |
| ai/continuity/context.py | Simplify → memory/context | ContextAssembler.assemble under store lock, selection and historical eligibility → projection and retrieval. step7s5b/f/g3 |
| ai/continuity/retrieval.py | Retain → memory/retrieval | relevant_groups, prior_exchanges, analysis ranking and follow-up focus. Consult semantic, never grant access. step7s5b/d/f |
| ai/continuity/semantic.py | Retain → memory/semantic | Optional OS embedding lookup, bounded per-profile vector caches. advanced_memory, G.3 provisioned vocabulary |
| ai/continuity/compaction.py | Simplify → memory/summaries | JSONSummaryStore checkpoint verification, legacy decoder, capture/commit, invokes independent segment helpers. compaction |
| ai/continuity/compaction_contracts.py | Consolidate → memory/summary_data | Prefix, source, candidate, checkpoint and compaction bounds owned by summary format. compaction |
| ai/continuity/segment_contracts.py | Consolidate → memory/summary_data | Segment capture, candidate and manifest types. Preserve incremental semantics. incremental_compaction |
| ai/continuity/segments.py | Simplify → memory/segments | Range capture/validation and commit. Depend on files and summary_data, remove import back to summaries by moving shared encode/compression primitives down. incremental_compaction |
| ai/continuity/summary_data.py | Consolidate → memory/summary_data | Canonical JSON, source, digest and output formats shared with maintenance and both summary readers. compaction, incremental_compaction |
| ai/continuity/task_findings.py | Simplify → memory/findings and retrieval | L3 owns archive_finding, withdraw, historical binding, recovery and locked check_delivery. Separate ranking into retrieval. Use supplied locked state and file primitives without importing transaction owner at runtime. step7s5d/f/g3, late_delivery |

New inference/__init__ only marks the backend package, no imports on load, verify startup. To keep maintenance cohesive, place the existing candidate computation with its codecs in summary_data where pure, execution and scheduling in maintenance. No extra stateful layer. Distribute profile primitives so storage can call approved, findings and summaries under its lock without those importing storage back. Keep the mandatory S01–S04 and P01–P04 tests even when an import edge disappears.
