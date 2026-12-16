"""One protected Gemma run over synthetic delivered or pending 7S5D receipts."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

from scripts.evaluate_step7s5a1 import SEED, append_exchange, check_model_holders
from app.ai.conversation.cancellation import TurnCancellationOwner


def cases(split):
    original = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())
    dev, held = original['dev'], original['held']
    ledger = Path('docs/STEP7S5C_NATIVE_RESULTS.md').read_text()

    def finding(trial, name):
        return ledger.split(f'## {trial} · ')[1].split(f'**{name}**')[1].split('```text\n')[1].split('\n```')[0]

    rooms = dev['juniper']
    previous = rooms['memory'] + ' ' + rooms['earlier'] + ' Which Juniper room qualifies?'
    ash = finding('M', 'juniper')
    # name, original task, finding, expected public content, optional recall, optional intervening correction
    if split == 'dev':
        from scripts.native_step7s5d import CHANGE, RECALL
        yield 'movie', dev['movie']['task'], (
            'Seven: small $69 and large $85 both fit, small saves $16. Nine: small $75 (8 seats), '
            'large $91 ($1 over). Book the small room for nine as it is within budget.'), dev['movie']['expected']
        yield 'train', dev['train']['task'], finding('M', 'train'), dev['train']['expected']
        for trial, issue in [('M', 'Room saving $20, not $22.'), ('A', 'Cedar ink 65 min fits time, $82 fails cost.')]:
            yield 'workshop'+trial, dev['workshop']['task'], finding(trial, 'workshop'), dev['workshop']['expected']+' '+issue
        yield 'fee', CHANGE, 'Neither qualifies. Elm $47 with eight seats, Ash $67 with ten seats.', (
            'Elm $47, $18 under but too small. Ash $67, $2 over. Neither.')
        yield 'inventory', dev['inventory']['task'], finding('J', 'inventory'), dev['inventory']['expected']
        yield 'stars', dev['stars']['task'], finding('M', 'stars'), dev['stars']['expected']
        yield 'missing', held['missing']['task'], 'Four guests paid $54 each, so the total was $216.', held['missing']['expected']
        yield 'old-error', 'Compare the studio rates of $38 and $18. How much cheaper is the second?', (
            'The second studio saves $22.'), 'Prior $22 was wrong, saves $20.', (
            'What was our studio savings conclusion, and was it right? Just use the figures above.')
        yield 'old-rates', 'Compare the studio rates of $38 and $18. How much cheaper is the second?', (
            'The second studio saves $22.'), 'Prior $22 was wrong, saves $20.', (
            'What did we conclude about the studio rates of $38 and $18? Was that right? Just reply here.')
        yield 'recall', previous, ash, rooms['expected'], RECALL
        yield 'change', previous, ash, 'Previously Ash. Now neither. Elm too small, Ash $67 over budget.', (
            'The Juniper workshop rooms now each have a mandatory $7 fee. Does our prior choice still qualify? Just reply here.')
        yield 'uncertain', held['conflict']['task'], 'Cannot promise seats. 30 is too few, 40 would fit. Confirm first.', held['conflict']['expected']
    else:
        yield 'freight', held['freight']['task'], 'Use C. It carries 15 by 12:15 and costs $82.', held['freight']['expected']
        yield 'outage', held['outage']['task'], 'Normally it fits. With rollback it runs too long.', held['outage']['expected']
        yield 'fares', held['fares']['task'], 'The pass costs $25, singles $28. Both fit. Save $3 with the pass.', held['fares']['expected']
        yield 'shuttle', held['revision']['earlier']+' Which shuttle fits and what does it cost?', (
            'West seats the group for $30.'), held['revision']['expected'], '', held['revision']['task']
        yield 'old-gap', 'Estimate the cost of painting our mural at $6 per square foot.', (
            'Our mural is 50 square feet, so it costs $300.'), 'Prior $300 conditional on unconfirmed area. Need area.', (
            'Can I rely on our old mural painting estimate? What was it based on? Just use our earlier messages.')
        yield 'packs', held['crates']['task'], '81 available, nine full packs of nine, no pieces left.', (
            'Preserve nine packs, zero left.'), 'What did we work out about the full packs and leftover pieces?'


def measure(app, out, name, task, answer, expected, query='', correction=''):
    from app.ai.reasoning.findings import _finding_text
    from app.ai.continuity.task_findings import recover_findings
    from app.ai.conversation.native import NativeModel
    from scripts.evaluate_step7s5d import publish

    if name == 'fee':
        room = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())['dev']['juniper']
        turn, _ = append_exchange(app, name, room['memory'], 'Got it.')
        app.edit_memory(proposal=dict(session_id=name, source_turn_id=str(turn), text=room['memory'], confirmed=True))
        append_exchange(app, name, room['earlier'], 'Okay.')
    session = app._session(name)
    key = uuid5(session.conversation_id, name)
    answer = _finding_text(json.dumps({'text': answer}), 2048)
    with patch('scripts.evaluate_step7s5d.uuid4', side_effect=[key, uuid4(), uuid4(), uuid4()]):
        publish(app._store, session, task, answer, deliver=bool(query))
    if correction:
        append_exchange(app, name, correction, 'Understood.')
    model = app._native_model
    model.seed = SEED
    prepare, stream = model.prepare, NativeModel._stream
    renders, samples = [], []

    def render(*args, **kwargs):
        prompt = prepare(*args, **kwargs)
        renders.append(prompt)
        return prompt

    def observe(owner, prompt, **kwargs):
        assert owner is model
        (out / (name+'.txt')).write_text(prompt.text)
        yield from stream(owner, prompt, **kwargs)
        samples.append((prompt, model.last_metrics))

    with patch.object(model, 'prepare', render), patch.object(NativeModel, '_stream', observe):
        started = monotonic()
        if query:
            token = TurnCancellationOwner().begin(uuid4())
            with app._scheduler.pause_background(cancellation=token):
                active = app.reserve(name, str(uuid4()), include_messages=False, text=query)
                result = app.run_turn(active, query, skip_memory=False, on_delta=lambda _: None)
                reply = result['reply']
                if result.get('task'):
                    app._scheduler.cancel_background(session.profile_id, UUID(result['task']['task_id']))
                    reply = ''
        else:
            with app._lock:
                def done():
                    status = app.task(name, key)
                    return status['status'] == 'consumed' or status.get('delivery_error')
                assert app._lock.wait_for(done, timeout=60)
                snapshot = app.snapshot(name)
                reply = snapshot['turns'][-1]['content'] if snapshot['version'] == snapshot['revision']+1 else ''
        elapsed = monotonic()-started
    prompt, metrics = samples[0]
    assert prompt.max_tokens == (256 if query else 384) and not prompt.reasoning_tokens
    initial = renders[0] if query else next(p for p in renders if 'Background findings generated' in p.text)
    pending = recover_findings(app._store, app._session(name), uuid4())
    assert bool(pending) == (not query and not reply)
    return dict(case=name, expected=expected, reply=reply, initial=len(initial.tokens), fitted=len(prompt.tokens),
                reserve=prompt.max_tokens, sampled=metrics.sampled_tokens, finish=metrics.finish_reason,
                first_text=round(metrics.first_text_seconds or 0, 3), native=round(metrics.total_seconds, 3),
                public=round(elapsed, 3), calls=len(samples), history='historical_analysis' in prompt.text,
                sha256=sha256(prompt.text.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['dev', 'held'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--delivery-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        directory = str(Path(directory).resolve())
        os.environ.update(AKANE_NEXT_DATA_DIR=directory+'/memory', AKANE_DATA_DIR=directory+'/legacy',
                          AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
        from app.companion.next_adapter import NextCompanion, SETTINGS
        from app.ai.conversation.character import load_l1_prompt
        assert SETTINGS.next_runtime == 'independent' and SETTINGS.next_auto_delegation and SETTINGS.next_async_delegation
        assert SETTINGS.next_l2_lazy_load and not SETTINGS.next_l2_concurrent and not SETTINGS.next_l2_remote_url
        for role, path in SETTINGS.model_files():
            check_model_holders(path, name=role)
        with closing(NextCompanion()) as app:
            assert app.root.resolve() == Path(directory).resolve()/'memory'
            app.start()
            model = app._native_model
            assert model.context_size == 4096 and model.supports_spoken_decisions
            assert len(model._llm.tokenize(load_l1_prompt().encode(), add_bos=False)) == 499
            for case in cases(args.split):
                if args.delivery_only and len(case) > 4 and case[4]:
                    continue
                dest = args.out / (case[0]+'.json')
                if not dest.exists():
                    row = measure(app, args.out, *case)
                    dest.write_text(json.dumps(row, ensure_ascii=False)+'\n')
                    print(case[0], row['finish'], row['fitted'], row['calls'], flush=True)
        for role, path in SETTINGS.model_files():
            check_model_holders(path, name=role)


if __name__ == '__main__':
    main()
