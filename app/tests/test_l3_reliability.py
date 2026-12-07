from dataclasses import replace
import fcntl
from hashlib import sha256
import json
from threading import Event
from uuid import uuid4, uuid5

import pytest

from app.ai.background.native import BackgroundLimits, _fit_automatic_finding
from app.ai.contracts import (ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult, DetachedBinding,
                              HistoryEntry, ReasoningContext, ReasoningMemory, required_finding_sources)
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.memory import JSONMemoryStore
from app.ai.continuity.memory_contracts import MemoryApproval
from app.ai.continuity.store import ContinuityConflict
from app.ai.continuity.task_findings import archive_finding, check_reasoning_context, recover_findings
from app.ai.conversation.cancellation import CancellationToken
from app.ai.conversation.model import ContextBudgetExceeded, PreparedPrompt
from app.ai.detached import DetachedExecutor, validated_finding
from app.ai.provenance import SourceAttribution
from app.companion.migrate_storage import migrate_default_storage
from app.companion.next_adapter import _PROFILE_ID
from app.core.config import (next_data_directory, next_preferences_directory, read_runtime_preferences,
                             write_runtime_preferences)


def committed_request(store, session, text, *, context=ReasoningContext(), support=()):
    turn = uuid4()
    source = SourceAttribution('user', f'{turn}:user')
    store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', text, attribution=source),
                      HistoryEntry(turn, 'assistant', 'Synthetic acknowledgment.'),
                      expected_revision=session.revision, expected_created_at=session.created_at)
    return DelegationRequest(turn, session.conversation_id, turn, text,
        ContextSnapshot(session.conversation_id, session.revision, profile_id=session.profile_id),
        source_context=(ContextRecord(text, (source,)), *support), source_turn_id=turn,
        session_created_at=session.created_at,
        detached=DetachedBinding(uuid4(), sha256(text.encode()).hexdigest(), context.sources), reasoning_context=context)


def token_for(request):
    return CancellationToken(request.turn_id, Event())


def completed(request, used=()):
    return DelegationResult(request.request_id, request.conversation_id, request.turn_id, 'completed',
        (ContextRecord('Synthetic finding.', (*required_finding_sources(request), *used)),))


def test_relocation_keeps_existing_identity_preferences_and_lock(tmp_path, monkeypatch):
    monkeypatch.delenv('AKANE_NEXT_DATA_DIR', raising=False)
    current = tmp_path / 'app/memory'
    previous = current / 'data'
    preferences = tmp_path / 'app/runtime'
    assert next_data_directory(tmp_path) == current
    profile = _PROFILE_ID
    popup = uuid5(profile, 'session:popup')
    with JSONContinuityStore(previous, profile) as store:
        session = store.create_session(popup)
        other = store.create_session()
        request = committed_request(store, session, 'I use archival ink.')
        memories = JSONMemoryStore(store)
        proposed = memories.propose(session.conversation_id, request.turn_id, request.task)
        record = memories.approve(proposed, approval=MemoryApproval(profile, proposed.memory_id, 'admit',
                                  store._clock(), True), expected_revision=0)
        archive_finding(store, request, completed(request).findings[0], token_for(request))
        write_runtime_preferences(previous, {'SHOW_INFERENCE_DETAILS': False})
        before = store.get_session(session.conversation_id)
        lock_inode = (previous / 'profiles' / str(profile) / '.lock').stat().st_ino
    with pytest.raises(ValueError, match='offline migration'):
        next_data_directory(tmp_path)
    migrate_default_storage(tmp_path, check_idle=lambda path: None)
    assert not previous.exists()
    assert next_data_directory(tmp_path) == current
    assert next_preferences_directory(tmp_path) == preferences
    assert read_runtime_preferences(preferences) == {'SHOW_INFERENCE_DETAILS': False}
    assert not (current / 'runtime-settings.json').exists()
    assert current.stat().st_mode & 0o777 == 0o700
    assert (current / 'sessions/popup.json').is_file()
    assert (current / 'sessions' / f'{other.conversation_id}.json').is_file()
    assert (current / 'findings/popup.json').is_file()
    with JSONContinuityStore(current, profile) as store:
        assert store.get_session(session.conversation_id) == before
        assert set(store.list_sessions()) == {before, other}
        assert JSONMemoryStore(store).get(record.memory_id) == record
        assert recover_findings(store, before, uuid4())[0][0].request_id == request.request_id
        lock = current / '.lock'
        assert lock.stat().st_ino == lock_inode
        with store._locked(), lock.open('r+') as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='identifiers must be UUID'):
            store.get_session('../popup')
    with pytest.raises(ValueError, match='Profile metadata does not match'):
        JSONContinuityStore(current, uuid4())
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'custom')
    assert next_data_directory(tmp_path) == tmp_path / 'custom'
    assert next_preferences_directory(tmp_path) == tmp_path / 'custom.settings'
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', 'app/memory/data')
    with pytest.raises(ValueError, match='Update AKANE_NEXT_DATA_DIR'):
        next_data_directory(tmp_path)


def test_offline_migration_refuses_multiple_profiles(tmp_path):
    source = tmp_path / 'akane_next/data'
    with JSONContinuityStore(source, _PROFILE_ID) as store:
        session = store.create_session(uuid5(_PROFILE_ID, 'session:popup'))
        original = source / 'profiles' / str(_PROFILE_ID) / 'sessions' / f'{session.conversation_id}.json'
    with JSONContinuityStore(source, uuid4()):
        pass
    before = original.read_bytes()
    with pytest.raises(ValueError, match='multiple profiles'):
        migrate_default_storage(tmp_path, check_idle=lambda path: None)
    assert original.read_bytes() == before
    assert not (tmp_path / 'app/memory').exists()


def test_offline_migration_refuses_popup_filename_collision(tmp_path):
    source = tmp_path / 'akane_next/data'
    with JSONContinuityStore(source, _PROFILE_ID) as store:
        session = store.create_session(uuid5(_PROFILE_ID, 'session:popup'))
    directory = source / 'profiles' / str(_PROFILE_ID) / 'sessions'
    original = directory / f'{session.conversation_id}.json'
    duplicate = directory / 'popup.json'
    duplicate.write_bytes(b'Unrecognized duplicate')
    with pytest.raises(ValueError, match='popup filename already exists'):
        migrate_default_storage(tmp_path, check_idle=lambda path: None)
    assert original.is_file()
    assert duplicate.read_bytes() == b'Unrecognized duplicate'


def test_offline_migration_rolls_back_on_failed_alias_rename(tmp_path, monkeypatch):
    source = tmp_path / 'app/memory/data'
    with JSONContinuityStore(source, _PROFILE_ID) as store:
        session = store.create_session(uuid5(_PROFILE_ID, 'session:popup'))
    original = source / 'profiles' / str(_PROFILE_ID) / 'sessions' / f'{session.conversation_id}.json'
    before = original.read_bytes()
    rename = type(source).rename

    def fail_one_rename(self, target):
        if target.name == 'popup.json':
            raise OSError('fixture alias rename failure')
        return rename(self, target)

    monkeypatch.setattr(type(source), 'rename', fail_one_rename)
    with pytest.raises(OSError, match='fixture alias rename failure'):
        migrate_default_storage(tmp_path, check_idle=lambda path: None)
    assert original.read_bytes() == before
    assert not (tmp_path / 'app/.memory-migration').exists()


def test_malformed_archive_and_invalid_sibling_never_replace_valid_findings(tmp_path):
    with JSONContinuityStore(tmp_path / 'state', uuid4()) as store:
        session = store.create_session()
        first = committed_request(store, session, 'Analyze the first fixture.')
        executor = DetachedExecutor(store, None, 100)
        executor.commit_finding(first, completed(first), token_for(first))
        filename, = (tmp_path / 'state').rglob('findings/*.json')
        archive = json.loads(filename.read_bytes())
        archive['findings'][str(uuid4())] = {'completed_at': 'bad'}
        bytes_with_bad_record = json.dumps(archive).encode()
        filename.write_bytes(bytes_with_bad_record)
        current = store.get_session(session.conversation_id)
        assert [row[0].request_id for row in recover_findings(store, current, uuid4())] == [first.request_id]
        assert filename.read_bytes() == bytes_with_bad_record

        second = committed_request(store, current, 'Analyze the second fixture.')
        executor.commit_finding(second, completed(second), token_for(second))
        executor.commit_finding(second, completed(second), token_for(second))
        current = store.get_session(session.conversation_id)
        assert {row[0].request_id for row in recover_findings(store, current, uuid4())} == {first.request_id, second.request_id}

        third = committed_request(store, current, 'Analyze the third fixture.')
        filename.write_bytes(b'{malformed JSON')
        executor.commit_finding(third, completed(third), token_for(third))
        preserved, = filename.parent.glob('*.orphaned-*.json')
        assert preserved.read_bytes() == b'{malformed JSON'
        assert recover_findings(store, store.get_session(session.conversation_id), uuid4())[0][0].request_id == third.request_id


def test_queued_correction_removes_optional_quote_but_foreign_evidence_is_rejected(tmp_path):
    with JSONContinuityStore(tmp_path / 'state', uuid4()) as store:
        session = store.create_session()
        source = committed_request(store, session, 'The print workshop is planned for Tuesday.')
        memories = JSONMemoryStore(store)
        draft = memories.propose(session.conversation_id, source.turn_id, source.task)
        old = memories.approve(draft, approval=MemoryApproval(store.profile_id, draft.memory_id, 'admit',
                               store._clock(), True), expected_revision=0)
        evidence = ReasoningMemory(old.memory_id, ContextRecord(old.content, (old.source.attribution,)),
                                   None, old.source.turn_created_at.date())
        context = ReasoningContext(memories=(evidence,))
        request = committed_request(store, store.get_session(session.conversation_id), 'Compare workshop options.',
                                    context=context)
        assert check_reasoning_context(store, memories, request, token_for(request)) == context

        newest = committed_request(store, store.get_session(session.conversation_id),
                                   'Correction: The print workshop is planned for Thursday.')
        draft = memories.propose(session.conversation_id, newest.turn_id, newest.task)
        memories.supersede(old.memory_id, draft, approval=MemoryApproval(store.profile_id, draft.memory_id,
                            'supersede', store._clock(), True), expected_revision=1)
        assert check_reasoning_context(store, memories, request, token_for(request)) == ReasoningContext()
        assert memories.get(draft.memory_id).content == newest.task

        foreign = replace(request, reasoning_context=ReasoningContext(memories=(replace(evidence, memory_id=uuid4()),)))
        with pytest.raises(ContinuityConflict, match='Approved reasoning context changed'):
            check_reasoning_context(store, memories, foreign, token_for(request))


def test_automatic_dialogue_uses_original_history_when_memory_store_is_unreadable(tmp_path):
    with JSONContinuityStore(tmp_path / 'state', uuid4()) as store:
        session = store.create_session()
        request = committed_request(store, session, 'Keep this original exchange.')
        JSONMemoryStore(store)
        archive, = tmp_path.rglob('memories.json')
        archive.write_bytes(b'{invalid private memory JSON')
        with pytest.raises(ValueError):
            JSONMemoryStore(store, validate=False).list_active(repair=False)
        assembler = ContextAssembler(store)
        assembly = assembler.assemble(store.get_session(session.conversation_id), use_summary=False,
            memory_ids=(), max_recent_turns=4, cancellation=token_for(request), automatic=True,
            automatic_memory_exclusions=())
        assert assembly.memories == ()
        assert assembly.context.snapshot.recent == store.transcript(session.conversation_id)
        assert archive.read_bytes() == b'{invalid private memory JSON'


def test_worker_fits_optional_evidence_without_shrinking_required_sources_or_reserves(tmp_path):
    class Tokenizer:
        context_size = 1640

        def prepare(self, messages, *, max_tokens, reasoning_tokens=0, reasoning_seconds=0):
            text = '\n'.join(message.content for message in messages)
            tokens = tuple(text.encode())[::4]
            private = min(reasoning_tokens, self.context_size - len(tokens) - max_tokens)
            if private < 1:
                raise ContextBudgetExceeded('No reasoning room')
            return PreparedPrompt(messages, text, tokens, max_tokens, reasoning_tokens=private,
                                  reasoning_seconds=reasoning_seconds)

    with JSONContinuityStore(tmp_path / 'state', uuid4()) as store:
        session = store.create_session()
        earlier = committed_request(store, session, 'Earlier analytical input that must reach Qwen in full.')
        small, large = (ReasoningMemory(uuid4(), ContextRecord(quote, (SourceAttribution('user', f'{uuid4()}:user'),)), None)
                        for quote in ('A short relevant note.', '鯉' * 900))
        context = ReasoningContext(memories=(large, small))
        request = committed_request(store, store.get_session(session.conversation_id), 'Current request, exactly preserved.',
                                    context=context, support=earlier.source_context)
        model = Tokenizer()
        limits = BackgroundLimits(max_output_tokens=256)
        fit = dict(deliberate=True, bounded_reasoning=True, cancellation=token_for(request))
        prompt, used = _fit_automatic_finding(model, request, limits, context, **fit)
        data = json.loads(prompt.messages[-1].content)
        assert data == {'task': request.task, 'earlier_context': earlier.task,
                        'approved_memories': [{'text': small.record.text, 'framing': None}]}
        assert used.memories == (small,)
        assert (prompt.reasoning_tokens, prompt.max_tokens) == (1024, 256)
        assert len(prompt.tokens) + prompt.reasoning_tokens + prompt.max_tokens <= model.context_size
        with pytest.raises(ContextBudgetExceeded):
            _fit_automatic_finding(model, request, replace(limits, max_prompt_tokens=50), context, **fit)

        result = completed(request, used.sources)
        executor = DetachedExecutor(store, None, 100)
        for invalid in (completed(request, (SourceAttribution('user', 'foreign'),)),
                        replace(result, findings=(replace(result.findings[0], text='<think>private'),))):
            with pytest.raises(ValueError):
                executor.commit_finding(request, invalid, token_for(request))
        assert not tuple(tmp_path.rglob('findings/*.json'))
        executor.commit_finding(request, result, token_for(request))
        recovered, = recover_findings(store, store.get_session(session.conversation_id), uuid4())
        assert recovered[0].detached.context_sources == used.sources
        assert validated_finding(recovered[0], recovered[1], 100) == result.findings[0]
