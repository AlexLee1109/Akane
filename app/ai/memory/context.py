"""Capture validated L3 context and its source references under the profile lock."""
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from math import isfinite
from typing import Literal
from uuid import UUID

from ..contracts import (
    ContextRecord, ContextSnapshot, ConversationContext, ConversationSession, HistoricalAnalysis, HistoryEntry,
    SourceAttribution,
)
from ..inference.templates import diagnostic_fingerprint, emit_prompt_diagnostic, get_prompt_capture
from ..inference.cancellation import CancellationToken
from .compaction import CONTEXT_REJECTED, CompactionLimits, SummaryEntry, JSONSummaryStore, SummaryCheckpoint, SummarySegment
from .storage import JSONContinuityStore
from .files import ContinuityConflict, _identifier
from .memory import (JSONMemoryStore, MemoryDetails, MemoryNotFound, MemoryRecord, credential_bearing,
                     inactive_ids, inactive_turns)
from .retrieval import complementary_exchange
from .retrieval import RecallFocus, prior_exchanges, related_exchanges, relevant_analysis, relevant_groups, subject_terms
from .findings import bound_source, delivery_uri, historical_evidence


@dataclass(frozen=True, slots=True)
class AutomaticContextPolicy:
    high_water: float = .78
    low_water: float = .60
    headroom_tokens: int = 128
    future_input_tokens: int = 128
    memory_tokens: int = 256
    max_memories: int = 4
    protected_exchanges: int = 2
    retry_advance_exchanges: int = 2
    segment_exchanges: int | None = None  # Legacy library policy; durable terminal opts into four.
    max_summary_segments: int = 4
    summary_tokens: int = 768
    compaction: CompactionLimits = field(default_factory=CompactionLimits)
    periodic_interval_seconds: float | None = 300.0
    advanced_memory: bool = False
    periodic_recent: int = 2

    def __post_init__(self):
        if type(self.advanced_memory) is not bool:
            raise ValueError('Advanced memory policy must be Boolean.')
        if not (isfinite(self.low_water) and isfinite(self.high_water)
                and 0 < self.low_water < self.high_water < 1):
            raise ValueError('Pressure thresholds must satisfy 0 < low < high < 1.')
        if any(type(value) is not int or value < 1 for value in (
            self.headroom_tokens, self.future_input_tokens, self.memory_tokens,
            self.max_memories, self.protected_exchanges, self.retry_advance_exchanges,
            self.max_summary_segments, self.summary_tokens, self.periodic_recent,
        )):
            raise ValueError('Automatic context bounds must be positive integers.')
        if self.segment_exchanges is not None and (type(self.segment_exchanges) is not int or not 1 <= self.segment_exchanges <= 8):
            raise ValueError('Segment bound must be between one and eight exchanges.')
        interval = self.periodic_interval_seconds
        if interval is not None and (type(interval) not in (int, float)
                                     or not isfinite(interval) or interval <= 0):
            raise ValueError('Periodic interval must be finite and positive or disabled with None.')


@dataclass(frozen=True, slots=True)
class AutomaticPromptInfo:
    requested_prompt_tokens: int
    prompt_tokens: int
    output_tokens: int
    memory_tokens: int
    included_memories: tuple[str, ...]
    excluded_memories: tuple[str, ...]
    fallback: bool
    summary_used: bool
    retained_turn_ids: tuple[UUID, ...]
    prepare_seconds: float
    error: str | None = None
    summary_tokens: int = 0
    included_segments: tuple[str, ...] = ()
    omitted_segments: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MaintenanceStatus:
    session_id: UUID
    state: str = 'idle'
    job_id: UUID | None = None
    source_revision: int | None = None
    boundary_exchanges: int = 0
    attempts: int = 0
    pressure: float | None = None
    error: str | None = None
    trigger: str | None = None
    method: str | None = None
    fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectedMemory:
    reference: str
    quote: str
    correction: bool
    details: MemoryDetails | None = None
    recorded_at: datetime | None = None
    supporting_refs: tuple[str, ...] = ()
    retrieval: Literal['related', 'followup', 'pinned'] | None = None
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class ContextReference:
    alias: str
    session_id: UUID
    turn_id: UUID
    role: Literal['user', 'assistant']
    source: SourceAttribution
    outcome: str = "completed"


@dataclass(frozen=True, slots=True)
class ProjectedSegment:
    reference: str
    text: str | None
    source: SourceAttribution
    entries: tuple[SummaryEntry, ...] = ()
    incomplete: bool = False
    related: tuple[tuple[ContextRecord, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class L3Projection:
    profile_id: UUID
    session_id: UUID
    session_created_at: datetime
    revision: int
    summary_id: UUID | None
    summary: tuple[SummaryEntry, ...]
    covered_turn_ids: tuple[UUID, ...]
    memories: tuple[ProjectedMemory, ...]
    references: tuple[ContextReference, ...]
    baseline_dialogue: tuple[HistoryEntry, ...]
    automatic: bool = False
    memory_token_budget: int = 256
    protected_exchanges: int = 2
    incomplete_turns: tuple[tuple[UUID, str], ...] = ()
    segment_mode: bool = False
    segments: tuple[ProjectedSegment, ...] = ()
    max_summary_segments: int = 4
    summary_token_budget: int = 768
    memory_date: date | None = None
    analysis: HistoricalAnalysis | None = None
    history: tuple[ContextRecord, ...] = ()
    historical_summary: ContextRecord | None = None
    dialogue_supplement: tuple[ContextRecord, ...] = ()
    memory_state: Literal['disabled', 'unavailable', 'missing', 'available'] = 'disabled'

    def history_groups(self, supplied, analysis):
        # Whole exchanges followed by the selected analysis's public continuation, if any.
        # Keep the existing boundary against importing a sibling exchange whose
        # reply is already in the local context. Within history, deduplicate per record.
        local = supplied.copy()
        if analysis:
            supplied.update((analysis.task, analysis.finding.text))
        for i in range(0, len(self.history), 2):
            group = self.history[i:i+2]
            if (len(group) == 1 and not analysis) or group[-1].text in local:
                continue
            if distinct := tuple(r for r in group if r.text not in supplied):
                yield distinct


@dataclass(frozen=True, slots=True)
class ContextTokenBudget:
    # All counterfactuals use the same identity/current input/output reserve and
    # L2 carrier. Baseline uses original dialogue without L3 audit metadata.
    baseline_tokens: int
    summary_augmented_tokens: int
    memory_augmented_tokens: int
    combined_tokens: int
    summary_contribution: int
    memory_contribution: int
    combined_memory_contribution: int
    summary_replacement_savings: int
    net_replacement_savings: int
    l2_contribution: int
    output_reservation: int
    context_size: int


@dataclass(frozen=True, slots=True)
class ContextSelectionStatus:
    profile_id: UUID
    session_id: UUID
    summary_enabled: bool
    memory_ids: tuple[UUID, ...]
    last_summary_state: Literal['disabled', 'missing', 'selected'] | None
    last_token_budget: ContextTokenBudget | None


@dataclass(frozen=True, slots=True)
class ContextAssembly:
    context: ConversationContext
    summary_state: Literal['disabled', 'missing', 'selected']
    summary: SummaryCheckpoint | None
    memories: tuple[MemoryRecord, ...]
    memory_lineages: tuple[tuple[MemoryRecord, ...], ...]
    segments: tuple[SummarySegment, ...] = ()
    excluded_memory_ids: tuple[UUID, ...] = ()
    historical_exchanges: tuple[tuple[HistoryEntry, ...], ...] = ()
    superseded_turns: frozenset[UUID] = frozenset()


def _dialogue(entries: tuple[HistoryEntry, ...]) -> tuple[HistoryEntry, ...]:
    # Retain interruptions. Inputs explicitly rejected before native entry
    # stay recoverable in the transcript without blocking every future turn.
    return tuple(e for e in entries if e.source.uri != CONTEXT_REJECTED
                 and (e.role == 'user' or e.outcome == 'completed'))


def _memory_evidence(records, revision, archives, projection, groups, selected, requested_pins,
                     user_exclusions, retrieval, limit, budget):
    methods = retrieval.pop('group_methods', ())
    lexical = retrieval.get('lexical_candidates', {})
    retrieval['lexical_candidate_ids'] = tuple(lexical)
    semantic_candidates = set(retrieval.get('semantic', {}).get('candidate_ids', ()))
    source_revisions = {}

    def record_evidence(record):
        source = record.source
        deletion = record.deletion.reason if record.deletion else None
        result = {'memory_id': str(record.memory_id), 'status': record.status,
                  'approved': record.approval.approved, 'approval_action': record.approval.action,
                  'supersedes': str(record.supersedes) if record.supersedes else None,
                  'superseded_by': str(record.superseded_by) if record.superseded_by else None,
                  'relationship': record.details.relationship if record.details else None,
                  'deletion_reason': deletion}
        if source is not None:
            if source.session_id not in source_revisions:
                # Transcript validation enforces one user entry per append revision.
                users = archives[source.session_id][1]
                source_revisions[source.session_id] = {turn_id: index for index, turn_id in enumerate(users, 1)}
            result['source'] = {'session_id': str(source.session_id), 'turn_id': str(source.turn_id),
                                'revision': source_revisions[source.session_id][source.turn_id], 'role': source.role,
                                'attribution_sha256': diagnostic_fingerprint(asdict(source.attribution))}
        return result

    selections, used = [], set()
    for index, (record, projected) in enumerate(zip(selected, projection.memories if projection else ())):
        category, supports = groups.get(record.memory_id, (None, ()))
        method = methods[index] if methods else ('pin' if retrieval['method'] == 'recency'
                                                 and record.memory_id in requested_pins else retrieval['method'])
        selections.append({'alias': projected.reference, 'method': method, 'category': category,
                           'correction': projected.correction, **record_evidence(record),
                           'supports': tuple({'alias': alias, **record_evidence(support)}
                                             for alias, support in zip(projected.supporting_refs, supports))})
        used.update(item.memory_id for item in (record, *supports))

    def exclusion(record):
        identifier = str(record.memory_id)
        if record.deletion and record.deletion.reason == 'source_unavailable':
            return 'source_validation'
        if record.status != 'active':
            return record.status
        if record.memory_id in user_exclusions:
            return 'user_excluded'
        if identifier in lexical:
            return lexical[identifier]['outcome']
        if identifier in semantic_candidates:
            return 'semantic_not_selected'
        if record.memory_id in requested_pins:
            return 'pin_not_selected'
        if retrieval['method'] == 'recency':
            return 'selection_limit'
        if retrieval['method'] == 'relevance' and retrieval['lexical_match_count'] == len(lexical):
            return 'no_retrieval_match'
        return 'not_selected'

    stored_records = records if records is not None else ()
    capped = stored_records[-128:]
    return {'transcript_revision': projection.revision if projection else None,
            'stored': {'observed': records is not None, 'revision': revision, 'count': len(stored_records),
                       'records': tuple(record_evidence(record) for record in capped)},
            'retrieval': retrieval, 'selection': {'limit': limit, 'token_budget': budget, 'groups': selections},
            'pinned_ids': tuple(map(str, requested_pins)),
            'excluded': tuple({'memory_id': str(record.memory_id), 'reason': exclusion(record)}
                              for record in capped if record.memory_id not in used),
            'stored_detail_omitted_count': len(stored_records) - len(capped)}


class ContextAssembler:
    """Borrow one profile store, including its derived recall index.

    Package-local unlocked validators are reused under one existing profile lock;
    public get() methods would recursively acquire that lock. No schema changes.
    """
    def __init__(self, store: JSONContinuityStore, *, max_memories: int = 4):
        if type(max_memories) is not int or max_memories < 1:
            raise ValueError('Selected memory bound must be a positive integer.')
        self.store = store
        self.max_memories = max_memories
        self._summaries: JSONSummaryStore | None = None
        self._memories: JSONMemoryStore | None = None

    def memory_ids(self, values: tuple[UUID, ...]) -> tuple[UUID, ...]:
        for value in values:
            _identifier(value)
        result = tuple(dict.fromkeys(values))
        if len(result) > self.max_memories:
            raise ValueError('Too many explicitly selected memories.')
        return result

    def automatic_ids(self, pinned: tuple[UUID, ...], *, excluded: tuple[UUID, ...] = ()) -> tuple[tuple[UUID, ...], tuple[UUID, ...]]:
        """Pinned first, then newest active approvals; recency is not relevance."""
        pinned = self.memory_ids(pinned)
        if self._memories is None:
            self._memories = JSONMemoryStore(self.store)
        with self.store._locked():
            _data, records = self._memories._state()
            return self._automatic_ids(records, pinned, excluded)

    def _automatic_ids(self, records, pinned, excluded):
        active = {r.memory_id: r for r in records if r.status == 'active'}
        if any(identifier not in active for identifier in pinned):
            raise MemoryNotFound('Pinned memory is no longer active for this profile.')
        ordered = (*pinned, *(r.memory_id for r in sorted(active.values(),
                    key=lambda r: (r.approval.approved_at, str(r.memory_id)), reverse=True)
                    if r.memory_id not in pinned and r.memory_id not in excluded))
        return ordered[:self.max_memories], ordered[self.max_memories:]

    def _prior_summary(self, query, archives, pairs, cancellation):
        """L1 fallback only. Require all covered turns to be eligible for dialogue recall."""
        terms = subject_terms(query)
        if len(terms) < 2:
            return None
        eligible = {pair[0].source.source_id for pair in pairs}
        best, score = None, 1
        for data, entries in archives:
            cancellation.raise_if_cancelled()
            try:
                session = self.store._session(data)
                legacy = self._summaries._read(session.conversation_id)
                if legacy:
                    self._summaries._validate_source(legacy, data, entries)
                manifest = self._summaries._segments(data, entries, legacy)
                candidates = [(s.candidate.text, s.sources, f'segment:{s.segment_id}') for s in manifest.segments[-4:]]
                if legacy:
                    candidates.extend((e.text, legacy.sources, f'summary:{legacy.checkpoint_id}')
                                      for e in legacy.candidate.entries)
                for text, sources, identifier in candidates:
                    if len(text) > 1000 or credential_bearing(text, None):
                        continue
                    hits = len(terms & subject_terms(text))
                    if hits > score and all(s.attribution.source_id in eligible for s in sources if s.role == 'user'):
                        source = bound_source(session, SourceAttribution('l3', identifier), text)
                        best = ContextRecord(text, (source,))
                        score = hits
            except (ContinuityConflict, OSError, ValueError, TypeError, RecursionError):
                continue
        return best

    def assemble(self, session: ConversationSession, *, use_summary: bool,
                 memory_ids: tuple[UUID, ...], max_recent_turns: int,
                 cancellation: CancellationToken, automatic: bool = False,
                 memory_token_budget: int = 256, protected_exchanges: int = 2,
                 segment_mode: bool = False, max_summary_segments: int = 4, summary_token_budget: int = 768,
                 automatic_memory_exclusions: tuple[UUID, ...] | None = None,
                 memory_query: str | None = None,
                 memory_focus: RecallFocus | None = None, include_analysis: bool = True) -> ContextAssembly:
        if session.profile_id != self.store.profile_id:
            raise ValueError('Context selection belongs to another profile.')
        if type(use_summary) is not bool or type(max_recent_turns) is not int or max_recent_turns < 1:
            raise ValueError('Invalid explicit summary/recent selection.')
        selected = self.memory_ids(memory_ids)
        capture = get_prompt_capture(cancellation.turn_id, session_id=session.conversation_id,
                                     profile_id=self.store.profile_id)
        archives = {} if capture is not None else None
        retrieval = {'method': 'disabled'} if capture is not None else None
        records = memory_data = None
        cancellation.raise_if_cancelled()
        # Initialize only explicitly requested readers, outside the capture lock.
        if use_summary and self._summaries is None:
            self._summaries = JSONSummaryStore(self.store)
        if (selected or automatic_memory_exclusions is not None) and self._memories is None:
            self._memories = JSONMemoryStore(self.store, validate=not automatic)
        with self.store._locked_session(session.conversation_id, cancellation) as (data, entries):
            current = self.store._session(data)
            if current.created_at != session.created_at:
                raise ContinuityConflict('Active session was deleted and replaced.')
            try:
                summary = self._summaries._read(current.conversation_id) if use_summary else None
                if summary is not None:
                    self._summaries._validate_source(summary, data, entries)
                manifest = self._summaries._segments(data, entries, summary) if use_summary else None
            except FileNotFoundError:
                summary = manifest = None
            except (ContinuityConflict, OSError, TypeError, ValueError):
                if not automatic:
                    raise
                summary = manifest = None
            state = ('selected' if summary else 'missing') if use_summary else 'disabled'
            segment_mode = segment_mode or bool(manifest and manifest.segments)
            segments = manifest.segments if manifest else ()
            if segments:
                state = 'selected'
            memories, lineages, references, projected_memories = [], [], [], []
            groups = {}
            pinned = selected
            excluded_ids = ()
            memory_date = None
            siblings = None
            if (automatic and include_analysis and memory_query is not None
                    and automatic_memory_exclusions is not None):
                # Reuse this lock's bounded, validated sibling window for approval
                # checks. Other source sessions are still loaded on demand.
                siblings = tuple(self.store._other_sessions(current.conversation_id, cancellation))
                archives = {}
                for document, turns in siblings:
                    sibling = self.store._session(document)
                    archives[sibling.conversation_id] = (sibling.created_at, {e.turn_id: e for e in turns[::2]})
            if selected or automatic_memory_exclusions is not None:
                # Selection and provenance checks share the locked archive used for context.
                try:
                    memory_data, records = self._memories._state(source_archive=(data, entries), archives=archives,
                                                                 repair=not automatic)
                except (OSError, TypeError, ValueError):
                    if not automatic:
                        raise
                    records = ()
                if automatic_memory_exclusions is not None:
                    if memory_query is None:
                        selected, excluded_ids = self._automatic_ids(records, selected, automatic_memory_exclusions)
                        if retrieval is not None:
                            candidates = (*selected, *excluded_ids[:128])
                            retrieval.update(method='recency', candidate_ids=tuple(map(str, candidates)),
                                             candidate_count=len(selected) + len(excluded_ids))
                    else:
                        if retrieval is not None:
                            retrieval['method'] = 'relevance'
                        active_ids = {record.memory_id for record in records if record.status == 'active'}
                        pinned = tuple(identifier for identifier in selected if identifier in active_ids)
                        previous_users = tuple(entry for entry in entries[-6:] if entry.role == 'user')
                        exchange = entries[-2:]
                        focus = (memory_focus if memory_focus and memory_focus.remaining > 0 and exchange
                                 and exchange[-1].outcome == 'completed'
                                 and exchange[-1].turn_id == memory_focus.turn_id else None)
                        memory_date = self.store._clock().date()
                        cache = self.store._approval_cache
                        groups = {group[0].memory_id: (selection, group[1:]) for selection, group in relevant_groups(
                            records, pinned, automatic_memory_exclusions, memory_query, previous_users, exchange, focus,
                            limit=self.max_memories, today=memory_date, cancellation=cancellation,
                            semantic=self.store._semantic_recall, evidence=retrieval,
                            term_index=cache[3] if cache and records is cache[2] else None,
                        )}
                        selected = tuple(groups)
                        used = set(selected) | {record.memory_id for _, support in groups.values() for record in support}
                        excluded_ids = tuple(record.memory_id for record in records
                                             if record.status == 'active' and record.memory_id not in used)
                elif retrieval is not None:
                    retrieval.update(method='explicit', candidate_ids=tuple(map(str, selected)), candidate_count=len(selected))
            if selected:
                by_id = {record.memory_id: record for record in records}
                for index, identifier in enumerate(selected, 1):
                    record = by_id.get(identifier)
                    if record is None or record.status != 'active':
                        raise MemoryNotFound('Selected memory is missing, deleted or superseded for this profile.')
                    memories.append(record)
                    alias = f'm{index}'
                    references.append(ContextReference(alias, record.source.session_id,
                                                       record.source.turn_id, 'user', record.source.attribution))
                    supporting_refs = []
                    selection, supports = groups.get(identifier, (None, ()))
                    for number, support in enumerate(supports, 2):
                        reference = f'{alias}/{number}'
                        supporting_refs.append(reference)
                        references.append(ContextReference(reference, support.source.session_id,
                                                           support.source.turn_id, 'user', support.source.attribution))
                    correction = record.supersedes is not None and not (
                        record.details and record.details.relationship == 'change')
                    projected_memories.append(ProjectedMemory(
                        alias, record.content, correction, record.details,
                        record.source.turn_created_at if record.details or selection else None,
                        tuple(supporting_refs), selection, bool(selection and identifier in pinned),
                    ))
                    chain = [record]
                    while chain[-1].supersedes is not None:
                        chain.append(by_id[chain[-1].supersedes])
                    lineages.append(tuple(reversed(chain)))
            if summary is not None or segments:
                boundary = 2 * (manifest.frontier if manifest else len(summary.covered_turn_ids))
                recent = _dialogue(self.store._conversation_entries(data, entries, after=boundary // 2))
                baseline = () if automatic else _dialogue(self.store._conversation_entries(data, entries))
            else:
                recent = _dialogue(self.store._conversation_entries(data, entries,
                    after=0 if automatic else max(0, current.revision - max_recent_turns)))
                baseline = recent
            # Keep unrelated statements in mixed turns. Only omit a whole
            # exchange when its entire user message was explicitly replaced.
            historical = ()
            analysis = historical_summary = None
            supplement = ()
            history = ()
            stale = set()
            if automatic and automatic_memory_exclusions is not None:
                # A summary or worker pair is indivisible. If the approval file
                # cannot be validated, withhold derivatives for this read.
                stale = ({e.turn_id for e in entries[::2]} if memory_data is None else
                         inactive_ids(current, entries, inactive_turns(records, set(automatic_memory_exclusions))))
            if automatic and memory_query is not None:
                if include_analysis and automatic_memory_exclusions is not None and memory_data is not None:
                    past = historical_evidence(
                        self.store, data, entries, memory_data, records, automatic_memory_exclusions, cancellation,
                        siblings)
                    if past.findings:
                        analysis = relevant_analysis(memory_query, past.findings, self.store._analysis_recall,
                                                     cancellation, recent, past.support)
                    chosen = prior_exchanges(memory_query, past.pairs, self.store._exchange_recall, cancellation)
                    # A repeated question immediately after two different deliveries
                    # is ambiguous. Avoid importing the other task's answer unless
                    # the older analysis was independently selected.
                    if (recent and chosen and chosen[0][0].text == memory_query
                            and chosen[0][0].source in past.followups
                            and not (analysis and analysis.origin)
                            and any(not item.origin and recent[-1].source.uri == delivery_uri(item.task_id)
                                    for item in past.findings)):
                        chosen = ()
                    history = tuple(ContextRecord(e.text, (e.source,)) for pair in chosen for e in pair)
                    if not current.revision and not analysis and not memories and not recent:
                        pair = complementary_exchange(memory_query, past.pairs, chosen, cancellation)
                        supplement = tuple(ContextRecord(e.text, (e.source,)) for e in pair)
                    if analysis and analysis.source in past.replies:
                        history += (past.replies[analysis.source],)
                    if use_summary and past.pairs and not history and not analysis:
                        historical_summary = self._prior_summary(memory_query, past.archives[1:], past.pairs, cancellation)
                replaced = {(r.source.turn_id, r.content) for r in records or () if r.status == 'superseded'
                            and r.source.session_id == current.conversation_id}
                if replaced:
                    whole = {e.turn_id for e in entries[::2] if (e.turn_id, e.text) in replaced}
                    recent = tuple(e for e in recent if e.turn_id not in whole)
                    stale.update(turn for turn, _ in replaced)
                if manifest and manifest.frontier:
                    # L2 accepts attributed originals, never aggregate model prose.
                    pairs = tuple(entries[i:i+2] for i in range(0, 2 * manifest.frontier, 2)
                                  if entries[i].turn_id not in stale and entries[i+1].outcome == 'completed')
                    ranked = related_exchanges(memory_query, pairs, historical=True, cancellation=cancellation)
                    selected_turns = {pair[0].turn_id for pair in ranked}
                    historical = tuple(pair for pair in pairs if pair[0].turn_id in selected_turns)
            projected_segments = []
            if summary and stale.intersection(summary.covered_turn_ids):
                summary = None
            if summary:
                references[:0] = [ContextReference(f's/{source.alias}', current.conversation_id,
                                                   source.turn_id, source.role, source.attribution, source.outcome)
                                  for source in summary.sources]
            if segment_mode:
                if summary:
                    projected_segments.append(ProjectedSegment('legacy', None, SourceAttribution('l3',f'summary:{summary.checkpoint_id}'),
                                                                entries=summary.candidate.entries))
                for index, segment in enumerate(segments, 1):
                    if stale.intersection(segment.covered_turn_ids):
                        continue
                    reference = f's{index}'
                    # These are already selected and checked for inactive sources.
                    # Expose the originals only when their summary is outside the window.
                    related = tuple(tuple(ContextRecord(e.text, (e.source,)) for e in pair)
                                    for pair in historical if pair[0].turn_id in segment.covered_turn_ids)
                    projected_segments.append(ProjectedSegment(
                        reference, segment.candidate.text, SourceAttribution('l3', f'segment:{segment.segment_id}'),
                        incomplete=any(s.outcome != 'completed' for s in segment.sources), related=related))
                    references.extend(ContextReference(f'{reference}/{s.alias}', current.conversation_id,
                                                       s.turn_id, s.role, s.attribution, s.outcome) for s in segment.sources)
            snapshot = ContextSnapshot(current.conversation_id, current.revision, recent=recent,
                                       profile_id=current.profile_id)
            projection = None
            if summary is not None or segments or memories or automatic or segment_mode:
                projection = L3Projection(
                    current.profile_id, current.conversation_id, current.created_at, current.revision,
                    summary.checkpoint_id if summary else None, summary.candidate.entries if summary and not segment_mode else (),
                    tuple(e.turn_id for e in entries[:2*manifest.frontier:2]) if manifest else (),
                    tuple(projected_memories), tuple(references), () if automatic else baseline, automatic, memory_token_budget,
                    protected_exchanges, tuple((entry.turn_id, entry.outcome) for entry in entries
                                               if entry.role == "assistant" and entry.outcome != "completed"),
                    segment_mode, tuple(projected_segments), max_summary_segments, summary_token_budget, memory_date, analysis,
                    history, historical_summary, dialogue_supplement=supplement,
                    memory_state=('disabled' if records is None else 'unavailable' if memory_data is None
                                  else 'available' if records else 'missing'),
                )
            cancellation.raise_if_cancelled()
            assembly = ContextAssembly(ConversationContext(snapshot, l3_projection=projection), state,
                                       summary, tuple(memories), tuple(lineages), segments, excluded_ids, historical,
                                       frozenset(stale))
        if capture is not None:
            emit_prompt_diagnostic(cancellation.turn_id, 'memory', lambda _: _memory_evidence(
                records, memory_data['revision'] if memory_data is not None else None, archives, projection, groups,
                assembly.memories, memory_ids, set(automatic_memory_exclusions or ()), retrieval,
                self.max_memories, memory_token_budget), session_id=current.conversation_id, profile_id=current.profile_id)
        return assembly
