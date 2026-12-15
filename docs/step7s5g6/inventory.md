# Retained app inventory at 5aa091b

Physical lines including comments and blanks, counted with splitlines. Excludes binary icon, secrets example and development trees. Directory paths below show the tracked production tree. Python symbols are top-level classes and public functions.

| Type | Files | Lines |
| --- | ---: | ---: |
| .py | 59 | 14963 |
| .md | 2 | 22 |
| .js | 4 | 2960 |
| .html | 1 | 132 |
| .css | 1 | 900 |
| Total | 67 | 18977 |

| File | Lines | Symbols |
| --- | ---: | --- |
| app/__init__.py | 0 | — |
| app/__main__.py | 24 | main |
| app/ai/__init__.py | 2 | — |
| app/ai/__main__.py | 68 | main |
| app/ai/automatic.py | 288 | AutomaticContextManager |
| app/ai/automatic_contracts.py | 74 | AutomaticContextPolicy, AutomaticPromptInfo, MaintenanceStatus |
| app/ai/background/__init__.py | 2 | — |
| app/ai/background/compaction.py | 241 | CompactionExecutor |
| app/ai/background/contracts.py | 93 | TaskState, validate_finding_text, execution_deadline, BackgroundJob, BackgroundResult |
| app/ai/background/l2_memory.py | 369 | L2ResourceError, L2CapacityError, L2LoadTimeout, MemoryReading, NativeMemoryPolicy, local_native_memory, _LoadCancellation, mac_memory, check_memory, check_model_holders, guarded_l2_load, guard_sequential_work |
| app/ai/background/native.py | 334 | prepare_automatic_finding, BackgroundLimits, NativeBackgroundExecutor |
| app/ai/background/remote.py | 218 | loopback_host, remote_worker_url, validate_worker_token, wire_json, read_object, task_message, read_task, read_finding, RemoteL2 |
| app/ai/background/remote_worker.py | 173 | _InferenceWorker, create_worker_app, main |
| app/ai/background/residency.py | 123 | Residency, LazyL2 |
| app/ai/background/scheduler.py | 798 | QueueFull, JobNotFound, JobConflict, SchedulerClosed, _Background, _Foreground, InferenceScheduler |
| app/ai/background/worker.py | 54 | BackgroundIntelligence, BackgroundWorker |
| app/ai/character.md | 12 | — |
| app/ai/compaction.py | 87 | CompactionOperation, Compactor |
| app/ai/context_contracts.py | 109 | ProjectedMemory, ContextReference, ProjectedSegment, L3Projection, ContextTokenBudget, ContextSelectionStatus |
| app/ai/continuity/__init__.py | 2 | — |
| app/ai/continuity/compaction.py | 275 | JSONSummaryStore |
| app/ai/continuity/compaction_contracts.py | 87 | CompactionLimits, SummarySource, CompactionPrefix, SummaryEntry, SummaryCandidate, SummaryCheckpoint, SummaryNotFound |
| app/ai/continuity/context.py | 376 | ContextAssembly, ContextAssembler |
| app/ai/continuity/json_store.py | 569 | JSONContinuityStore |
| app/ai/continuity/memory.py | 671 | credential_bearing, memory_details, details_json, turn_digest, JSONMemoryStore |
| app/ai/continuity/memory_contracts.py | 119 | MemorySource, MemoryDetails, MemoryProposal, MemoryDraft, MemoryApproval, MemoryDeletion, MemoryRecord, MemorySnapshot, MemoryNotFound, InvalidMemorySource |
| app/ai/continuity/retrieval.py | 302 | RecallFocus, subject_terms, related_exchanges, prior_exchanges, relevant_analysis, semantic_candidates, relevant_groups |
| app/ai/continuity/segment_contracts.py | 69 | SegmentCapture, SegmentCandidate, SummarySegment, SegmentManifest |
| app/ai/continuity/segments.py | 198 | parse_segment, segment_content, range_digest, base_identity, encode, decode, read_validated, validate_candidate, capture, commit |
| app/ai/continuity/semantic.py | 152 | SemanticRecall |
| app/ai/continuity/store.py | 68 | ContinuityConflict, SessionNotFound, ContinuityStore |
| app/ai/continuity/summary_data.py | 80 | data_json, sources_for, source_content, summary_content, validate_entries, parse_output |
| app/ai/continuity/task_findings.py | 544 | delivery_uri, earlier_task_source, checked_task_pair, checked_task_origin, check_reasoning_context, archive_finding, withdraw_finding, recover_findings, bound_source, HistoricalEvidence, check_delivery, historical_evidence, delete_session_findings |
| app/ai/contracts.py | 455 | Profile, ConversationSession, HistoryEntry, ContextRecord, ContextSnapshot, DetachedBinding, ReasoningMemory, HistoricalAnalysis, historical_dialogue, ReasoningContext, TaskReference, DeliveryClaim, DelegationRequest, required_finding_sources, user_source_turn, GenerationInfo, DelegationResult, TaskStatus, MemoryOperation, ConversationContext, AttachedResult, InteractionRequest |
| app/ai/conversation.md | 10 | — |
| app/ai/conversation/__init__.py | 2 | — |
| app/ai/conversation/cancellation.py | 119 | GenerationCancelled, CancellationCause, CancellationSignal, CancellationToken, TurnCancellationOwner |
| app/ai/conversation/character.py | 32 | load_character, load_conversation, combine_l1_instructions, load_l1_instruction_sources, load_l1_prompt |
| app/ai/conversation/context.py | 534 | data_message, dialogue_evidence, initial_fit_evidence, task_status_data, application_data, compact_background, prepare_selected, prepare_automatic |
| app/ai/conversation/decisions.py | 324 | DirectDecision, DelegateDecision, SpokenReplyBody, SpokenDecisionDecoder, validate_decision, _String, DecisionDecoder |
| app/ai/conversation/events.py | 85 | UserTextReceived, ReplyStarted, ReplyTextDelta, TaskReceipt, ReplyCompleted, ReplyCancelled, ReplyFailed, ReplyDelegated |
| app/ai/conversation/gemma.py | 191 | renderer_policy_sha256, format_gemma |
| app/ai/conversation/interaction.py | 587 | InteractionModel |
| app/ai/conversation/model.py | 82 | ChatMessage, PreparedPrompt, ContextBudgetExceeded, DialogueModel |
| app/ai/conversation/native.py | 658 | GenerationMetrics, NativeModel |
| app/ai/conversation/recent.py | 34 | RecentDialogue |
| app/ai/delegation.py | 58 | AutoDelegationLimits, AuthorizedTask |
| app/ai/detached.py | 59 | committed_origin, validated_finding, DetachedExecutor |
| app/ai/host.py | 1372 | CommitPending, InferenceDraining, _DelegationBudgetExceeded, _Selection, _Exchange, _Admission, _Acknowledgment, ConversationHost |
| app/ai/prompt_diagnostics.py | 107 | text_fingerprint, diagnostic_fingerprint, implementation_identity, _PromptCapture, capture_prompt_diagnostics, get_prompt_capture, preparing_prompt_capture, emit_prompt_diagnostic |
| app/ai/provenance.py | 11 | SourceAttribution |
| app/ai/terminal.py | 236 | chat |
| app/companion/__init__.py | 1 | — |
| app/companion/migrate_storage.py | 143 | migrate_default_storage |
| app/companion/next_adapter.py | 1305 | ApplicationBusy, ForegroundParked, ActiveTurn, ReplayedTurn, _RequestRecord, _ModelRuntime, NextCompanion |
| app/companion/server.py | 508 | local_host, session_key, safe_error, stream_events, create_app, _Server, BackgroundServer, serve, serve_in_thread |
| app/core/config.py | 408 | coerce_bool, Settings, next_data_directory, next_preferences_directory, read_runtime_preferences, write_runtime_preferences, runtime_preference_view, load_settings, popup_backend_is_local |
| app/core/gguf.py | 95 | gguf_architecture |
| app/server.py | 8 | — |
| app/ui/assets.py | 19 | resolve_ui_asset |
| app/ui/popup.py | 961 | _NoRedirect, Frame, PopupLayout, WindowApi, PopupApp, launch_popup |
| app/ui/static/app.js | 2419 | — |
| app/ui/static/background-tasks.js | 155 | — |
| app/ui/static/index.html | 132 | — |
| app/ui/static/runtime-settings.js | 184 | — |
| app/ui/static/styles.css | 900 | — |
| app/ui/static/subtitles.js | 202 | — |

## Ownership and dependencies

- `python -m app` selects popup or companion server. app/server.py exports historical ASGI access. app/companion/next_adapter.py owns local lifecycle and session-scoped editor observations. app/core/config.py resolves defaults, process overrides and validated settings. app/core/gguf.py checks artifacts. `akane-next` uses app.ai.__main__ for diagnostics and explicit chat. background/remote_worker.py is an optional service outside these local runs.
- ConversationHost owns authority, disclosure, delegation and pins. One InferenceScheduler per independent owner, one local sequential native slot. LazyL2 owns the worker's cold start and unload. NativeModel holds each actual binding, context and sampler. L1 dialogue, L2 automatic findings and maintenance use distinct contracts and budgets.
- ContextAssembler and L3Projection supply recent turns, approvals, segments and archives. JSONContinuityStore owns the profile lock and atomic persistence. JSONMemoryStore, JSONSummaryStore and task_findings handle their respective evidence and dependency checks. AutomaticContextManager schedules bounded maintenance with recent exchanges protected.
- Python ≥3.11. pyproject.toml declares FastAPI ≥0.141.1 below 1 and uvicorn ≥0.52.1 below 1. Optional popup uses pywebview ≥6.2.1 below 7. Local native uses llama-cpp-python 0.3.38 and GGUFs. Platform-specific Apple acceleration, system sentence embeddings, lsof and memory counters matter to this measured path. Development uses setuptools ≥68 for builds, pytest ≥8 below 10, Node's test runner, scripts, synthetic fixtures and linked GGUF vocabularies. No dependency changes.

## Hypotheses for 7S6A

Measure reachability before deletion. Check app/server.py re-exports, terminal diagnostic protocols, old synchronous and remote branches against installed commands and external callers. Check delegation and interaction wrappers, repeated attachment and receipt serialization, multiple status views and the duplicated fit and context representations. Verify whether predispatch, post-load and locked validations guard distinct races before combining anything. Measure retained prompts, executor output, inference bookkeeping, semantic caches and archive reads separately. Test old-store readers and migration before removing compatibility. Audit repeated evaluation harnesses, generated ledgers and 738 workspace-only tests for unique coverage. None of these candidates is declared dead or removed here.
