"""Isolated L3 retrieval evaluation with native templates, no weight loads or sampling."""

from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from app.ai.reasoning.tasks import BackgroundLimits
from app.ai.reasoning.findings import _fit_automatic_finding
from app.ai.contracts import ContextRecord, DelegationRequest, GenerationInfo, HistoryEntry, InteractionRequest
from app.ai.continuity.compaction import JSONSummaryStore
from app.ai.continuity.compaction_contracts import CompactionLimits
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.memory import JSONMemoryStore
from app.ai.continuity.memory_contracts import MemoryApproval
from app.ai.continuity.segment_contracts import SegmentCandidate
from app.ai.conversation.cancellation import TurnCancellationOwner
from app.ai.conversation.gemma import format_gemma
from app.ai.conversation.interaction import InteractionModel
from app.ai.conversation.native import NativeModel
from app.ai.host import ConversationHost
from app.core.config import SETTINGS


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    required: tuple = ()
    forbidden: tuple = ()
    quotes: tuple = ()
    history: tuple = ()
    operation: str = ''
    attach: bool = False
    compact: int = 0


NOISE = tuple(f'Index {i} ' + 'log entry ' * 155 for i in range(10))
PLANS = ('Cedar deployment uses 6 GB and takes 12 minutes.', 'Pine deployment uses 9 GB and takes 8 minutes.')
DEV = (
    Case('preference', 'Which colors do I prefer for my charts?', ('ochre',), ('trains',),
         ('I prefer muted ochre for charts.', 'I prefer late trains.')),
    Case('paraphrase', 'Which hot beverage do I like best?', ('jasmine',), ('Fern Ridge',),
         ('My favorite warm drink is jasmine tea.', 'The best hiking trail is Fern Ridge.')),
    Case('topic shift', 'How do I change a bicycle tire?', (), ('tea order',), ('I change my tea order every week.',)),
    Case('project', 'What did I say about how to organize our Juniper files?', ('volume C',),
         quotes=('Juniper documents belong on volume C.',)),
    Case('implicit', 'Compare those two approaches.', PLANS, history=PLANS),
    Case('pressure', 'Which telemetry buffer did we settle on?', ('384 KiB',),
         history=('Telemetry buffer size set to 384 KiB.', *NOISE)),
    Case('memory pressure', 'Which control surface did I select?', ('trackball',),
         quotes=('My selected control surface is a trackball.',), history=(*NOISE[:7], 'index ' * 180)),
    Case('reasoning reserve', 'What is the Atlas capacity? Input:' + ' x' * 466, ('53 spaces',),
         history=('Atlas capacity:' + ' b' * 200, 'Atlas capacity is 53 spaces.')),
    Case('topical distractor', 'Which format did I choose for the archive export?', ('tar.gz',), ('film',),
         ('My archive export format is tar.gz.', 'My archive stores film negatives.')),
    Case('correction', 'What is the Orion storage quota?', ('72 GB',), ('42 GB',),
         ('Orion storage quota is 42 GB.', 'Correction to 72 GB.'), operation='supersede'),
    Case('same session', 'What is the Orion storage quota?', ('72 GB',), ('42 GB',),
         ('Orion storage quota is 42 GB.', 'Orion storage quota is now 72 GB.'), operation='local'),
    Case('segments', 'What is the Falco cache capacity?', ('831 pages',),
         history=('Falco cache holds 831 pages.', 'Folding desk.', 'Winter rain.', 'Garden gate.',
                  'Weekend walk.', 'Coffee filter.', 'Wind speed.'), compact=5),
    Case('revoked', 'What was my atlas identifier?', (), ('K723',), ('Atlas identifier K723.',), operation='delete'),
    Case('attachment', 'Calculate the remaining balance.', ('91 credits',),
         history=('Initial balance 91 credits.',), attach=True),
)
HELD = (
    Case('preference', 'What material did I choose for the telescope stand?', ('walnut',), ('flute',),
         ('I chose walnut for the telescope stand.', 'I choose a silver flute.')),
    Case('semantic', 'I need a quiet place to read books.', ('silent libraries',), ('bicycle',),
         ('I prefer silent libraries for reading.', 'I need a place to park my bicycle.')),
    Case('empty', 'How many minutes in an hour?', (), ('violin',), ('My violin is maple.',)),
    Case('two designs', 'Which of them is faster?', ('14 ms', '11 ms'),
         history=('Arbor pipeline latency is 14 ms.', 'Lake pipeline latency is 11 ms.')),
    Case('constraint', 'Evaluate the Beacon migration against its outage limit.', ('18 minutes', '12 minutes'),
         history=('Beacon migration outage limit is 18 minutes.', *NOISE[:5], 'Beacon migration takes 12 minutes.')),
    Case('revised', 'How many Nimbus seats are booked?', ('31 seats',), ('22 seats',),
         ('Nimbus reservation for 22 seats.', 'Nimbus updated to 31 seats.'), operation='local'),
    Case('pending', 'Where is the orchid nursery?', (), ('Caldera',),
         ('The orchid nursery is in Caldera.',), operation='pending'),
    Case('support', 'Calculate the combined ticket cost.', ('17 adults', '6 credits'),
         history=('17 adults will attend.', 'A ticket costs 6 credits.'), attach=True),
    Case('historical', 'Which Mosaic raster format did we choose?', ('TIFF',),
         history=('Mosaic raster format is TIFF.', 'Beach notes.', 'Train times.', 'Autumn fog.',
                  'Pear harvest.', 'Aquarium plants.', 'Paint samples.', 'Roof tiles.'), compact=6),
)


@contextmanager
def vocabulary(role):
    from llama_cpp import _internals, llama_cpp
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter

    llama_cpp.llama_backend_init()
    params = llama_cpp.llama_model_default_params()
    params.vocab_only, params.n_gpu_layers, params.use_mmap = True, 0, False
    path = dict(SETTINGS.model_files())[role]
    with closing(_internals.LlamaModel(path_model=str(path), params=params, verbose=False)) as vocab:
        def special(token):
            return vocab.detokenize([token], special=True).decode() if token >= 0 else ''
        formatter = Jinja2ChatFormatter(vocab.metadata()['tokenizer.chat_template'],
                                       eos_token=special(vocab.token_eos()), bos_token=special(vocab.token_bos()))
        model = NativeModel.__new__(NativeModel)
        model.architecture = vocab.metadata()['general.architecture']
        model._llm = SimpleNamespace(_model=vocab, token_eos=vocab.token_eos,
                                     detokenize=vocab.detokenize, tokenize=vocab.tokenize)
        model.context_size = SETTINGS.next_l1_context_size if role == 'L1' else SETTINGS.next_l2_context_size
        model._formatter = partial(format_gemma, formatter) if role == 'L1' else formatter
        model.spoken_token_grammar = True
        yield model


def seed(store, case, token):
    session = store.create_session()
    origin = session if case.operation == 'local' else store.create_session()
    memories = JSONMemoryStore(store)
    now = datetime.now(timezone.utc)

    def append(target, text):
        turn = uuid4()
        store.append_turn(target.conversation_id, HistoryEntry(turn, 'user', text),
                          HistoryEntry(turn, 'assistant', '[fixture]'))
        return turn

    prior = None
    for text in case.quotes:
        turn = append(origin, text)
        proposal = memories.propose(origin.conversation_id, turn, text)
        if case.operation == 'pending':
            memories.stage(origin.conversation_id, ((turn, text, None),))
            continue
        update = prior and case.operation in ('supersede', 'local')
        approval = MemoryApproval(store.profile_id, proposal.memory_id, 'supersede' if update else 'admit', now, True)
        options = dict(approval=approval, expected_revision=memories.list_active().revision)
        prior = memories.supersede(prior.memory_id, proposal, **options) if update else memories.approve(proposal, **options)
        if case.operation == 'delete':
            memories.delete(prior.memory_id, approval=replace(approval, action='delete'), expected_revision=1)
    for text in case.history:
        append(session, text)
    if case.compact:
        summaries, limits = JSONSummaryStore(store), CompactionLimits()
        for text in case.history[:case.compact]:
            capture = summaries.capture_segment(session.conversation_id, max_exchanges=1, limits=limits, cancellation=token)
            candidate = SegmentCandidate(text, 1, now, 'fixture', None, 256, 64, GenerationInfo(300, 64, 64, 1, 2))
            summaries.commit_segment(capture, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)
    return store.get_session(session.conversation_id)


def measure(store, case, model, role):
    token = TurnCancellationOwner().begin(uuid4())
    session = seed(store, case, token)
    assembler, timings = ContextAssembler(store), []
    for _ in range(6):
        start = perf_counter()
        assembly = assembler.assemble(session, use_summary=True, memory_ids=(), max_recent_turns=8,
                                      cancellation=token, automatic=True, segment_mode=True,
                                      automatic_memory_exclusions=(), memory_query=case.query)
        context = assembly.context
        sources = ()
        if case.attach:
            first = context.snapshot.recent[0]
            sources = (ContextRecord(first.text, (first.source,)),)
            context = replace(context, task_support=sources[0])
        request = InteractionRequest(session.conversation_id, token.turn_id, case.query, context, 'decision')
        if role == 'L2':
            host = SimpleNamespace(last_context_assembly=assembly)
            evidence = ConversationHost._reasoning_context(host, request, token)
        timings.append(round((perf_counter() - start) * 1000, 3))
    if role == 'L1':
        engine = InteractionModel(model, decision_protocol='spoken')
        prompt, _ = engine._assemble(request, context.snapshot.recent)
        assert case.query in prompt.text
    else:
        task = DelegationRequest(token.turn_id, session.conversation_id, token.turn_id, request.text,
                                 source_context=(ContextRecord(request.text, (request.source,)), *sources))
        prompt, _ = _fit_automatic_finding(model, task, BackgroundLimits(max_output_tokens=256, max_seconds=120),
                                          evidence, deliberate=True, bounded_reasoning=True, cancellation=token)
        data = json.loads(prompt.messages[-1].content)
        assert data['task'] == case.query and prompt.reasoning_tokens == 1024
        if sources:
            assert data['earlier_context'] == sources[0].text
        if case.name == 'reasoning reserve':
            assert case.history[0] not in prompt.text
    assert prompt.max_tokens == 256 and len(prompt.tokens) + prompt.max_tokens + prompt.reasoning_tokens <= model.context_size
    return dict(name=case.name, role=role, tokens=len(prompt.tokens), cold_ms=timings[0], warm_ms=median(timings[1:]),
                required=len(case.required), missing=[s for s in case.required if s not in prompt.text],
                unwanted=[s for s in case.forbidden if s in prompt.text],
                duplicates=[s for s in case.required if prompt.text.count(s) > 1])


if __name__ == '__main__':
    for role in ('L1', 'L2'):
        with vocabulary(role) as model:
            for split, cases in (('dev', DEV), ('held', HELD)):
                for case in cases:
                    with TemporaryDirectory() as root, JSONContinuityStore(Path(root).resolve(), uuid4()) as store:
                        print(json.dumps(dict(split=split, **measure(store, case, model, role))), flush=True)
