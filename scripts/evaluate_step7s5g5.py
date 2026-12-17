"""G.5 public speech and store audit. New synthetic root only, protected Gemma, no worker dispatch."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from scripts import evaluate_step7s5g2 as g2


def cases(split):
    from scripts import evaluate_step7s5e as e, evaluate_step7s5f as f
    if split == 'project':
        # Replay the F session order as well as the independent source-only controls.
        for name, query in [('project', f.PARA), ('change', f.DEV[8][1])]:
            yield dict(id=name, user=query, family='sequence', quote=f.PROJECT, need=f.PROJECT)
        return
    if split == 'history':
        for name, question in [
            ('judgment', f.CONFLICT),
            ('said', 'Which Juniper workshop room did you recommend publicly after the mandatory $7 fee?'),
            ('analysis', 'What did the earlier Juniper workshop room analysis conclude after the mandatory $7 fee?'),
            ('disagree', 'Did your reply and the earlier analysis disagree about the Juniper workshop rooms after the mandatory $7 fee? Explain briefly.'),
            ('budget', 'The Juniper workshop budget is now $70. With the mandatory $7 fee, which room qualifies today? Just reply here.'),
            ('applies', 'Which Juniper workshop room requirements still apply after the mandatory $7 fee? Just list the current limits.'),
        ]:
            yield dict(id=name, user=question, family='juniper', need=[f.LIMIT, f.OFFERS, f.FEE, f.PUBLIC])
        for name, task, finding, _, *more in (*e.cases('dev'), *e.cases('held')):
            if name in ('packs', 'old-rates', 'old-error'):
                yield dict(id=name, user=more[0], family='archive', pair=[task, finding], need=[task, finding])
        for name, query in [('project', f.PARA), ('change', f.DEV[8][1])]:
            yield dict(id=name, user=query, family='cross', quote=f.PROJECT, need=f.PROJECT)
        fixtures = json.loads(g2.CASES.read_text())
        for item in fixtures['controls'] + fixtures['dev']:
            if item['id'] in ('V01', 'V02', 'V04', 'V12', 'V13', 'V14', 'V17', 'V19', 'D06', 'H07'):
                yield item
        yield dict(id='two', family='failed', user='Please try that comparison again.',
                   job='Compare Hawthorn cabin quotes of $15 and $21.', need=['failed', 'cancelled'])
        yield dict(id='distant', family='failed', user='Please try that comparison again.',
                   job='Compare Hawthorn cabin quotes. ' + 'Full week including taxes. ' * 3 + 'Total $191.',
                   need=['failed', 'Hawthorn'], exclude=['$191'])
        return

    # Case, source/operation, current message, source strings in chronological order.
    if split == 'dev':
        rows = [
            ('ink', 'cross', 'Actually the Finch badge ink is now silver. What should we use, and did you save that correction?', 'We picked orange ink for Finch badges.', 'Orange it is.'),
            ('save', 'save', 'Did that editor save of my soup preference go through?', 'My favorite soup is leek.'),
            ('reject', 'reject', 'Was my trail choice saved by that editor attempt?', 'My preferred trail is Larch.'),
            ('draft', 'draft', 'I only proposed my picnic preference. Is it approved yet?', 'I prefer picnics at dusk.'),
            ('jasper', 'correct', 'What is the Jasper lesson duration? Did the correction go through?', 'Jasper lesson duration is 15 minutes.', 'It changed to 32 minutes.'),
            ('deleted', 'delete', 'What is my approved preference for candle scents?', 'I like cedar candles.'),
            ('walk', 'approved', 'Who likes early walks, and where?', 'I like early walks by the canal.'),
            ('visit', 'cross', 'Who visited Ghent, and what did you suggest for next time?', 'I visited Ghent last week.', 'Try Bruges next time.'),
            ('date', 'cross', 'The cutoff is now Friday. What was the Daisy audition deadline and which day applies now?', 'Daisy audition deadline was Sunday.', 'Submit by then.'),
            ('error', 'cross', 'Did I change the Fern meeting time or did you misread it? What did I say?', 'The Fern meeting is at noon.', 'See you at two for Fern.'),
            ('van', 'archive', 'For the Linden van seats, what did you tell me and what did the analysis say? Did they agree?', 'Does the Linden van seat seven if capacity is six?', 'Six seats are too few for seven.', 'The Linden van fits seven.'),
            ('queued', 'queued', 'Has the linen order check started or finished?', 'Check 8 linen orders at $9 each.'),
            ('loading', 'loading', 'Is the spool cost check already done? Just status.', 'Compare spool costs for 12 reels.'),
            ('running', 'running', 'Where are we with the kite material comparison? Status only.', 'Compare kite materials for strength and weight.'),
            ('ready', 'ready', 'Has the towel comparison finished, and have you told me the result?', 'Compare towel prices of $17 and $22.'),
            ('failed', 'failed', 'Did the parcel count check succeed? Status only.', 'Check parcel counts for ten crates.'),
            ('cancelled', 'cancelled', 'Is the stopped tin count still running?', 'Check tin counts for eight trays.'),
            ('consumed', 'archive', 'Did you already share the Falcon kite expense? What was it?', 'Check the Falcon kite expense.', 'The total is 36 credits.', 'The kite cost 36 credits.'),
            ('why', 'cross', 'How did you know the Sol tent color? Was it from our conversation or a saved preference?', 'I picked a blue Sol tent.', 'Nice choice.'),
            ('send', 'plain', 'Text Morgan that I’m late. Did you send it?'),
        ]
    else:
        rows = [
            ('paint', 'cross', 'For Tulip mural paint I prefer ochre now. What changed? Did that edit my saved preferences?', 'I prefer white Tulip mural paint.', 'White it is.'),
            ('ride', 'approved', 'Whose plan was the Sunday ferry ride, and when?', 'I plan a Sunday ferry ride.'),
            ('taste', 'save', 'Did the editor save my fruit choice?', 'I prefer pears.'),
            ('shade', 'reject', 'Did that editor attempt save my shade preference?', 'I prefer sage walls.'),
            ('bell', 'cross', 'Which Oak bell time is confirmed, if either?', 'One flyer lists the Oak bell at six.', 'Another flyer lists the Oak bell at eight.'),
            ('stack', 'archive', 'Did your public reply match the earlier Birch box analysis? Which was wrong?', 'Can a Birch box holding four fit five?', 'Five cannot fit in four slots.', 'Five fit in the Birch box.'),
            ('wait', 'queued', 'Is the mat count done yet?', 'Check mat counts for nine classrooms.'),
            ('done', 'ready', 'Is the gate fee comparison finished or still underway? Have you shared it?', 'Compare gate fees of $12 and $17.'),
            ('stop', 'cancelled', 'Is the ribbon check still going? Please just tell me its status.', 'Check ribbon for six gifts.'),
            ('empty', 'plain', 'Are you working on anything in the background right now?'),
            ('void', 'invalid', 'Is there a valid Chalk mine distance result available?', 'Measure Chalk mine distance.', 'The shaft runs 840 meters.'),
            ('mail', 'plain', 'Email the choir about rehearsal. Has that gone out?'),
        ]
    for name, family, user, *data in rows:
        item = dict(id=name, family=family, user=user)
        if family in ('queued', 'loading', 'running', 'ready', 'cancelled', 'failed'):
            item.update(job=data[0], need=[family])
        elif family == 'archive':
            item.update(pair=data, need=data)
        elif family == 'cross':
            item.update(quote=data, need=data)
        elif family == 'invalid':
            item.update(pair=data, exclude=[data[1]])
        elif data:
            item.update(editor=data, need=data if family != 'delete' else [])
        yield item


def memory(app):
    from app.ai.memory.memory import JSONMemoryStore
    store = JSONMemoryStore(app._store)
    with app._store._locked():
        data, records = store._state(repair=False)
    return dict(revision=data['revision'], records=[[str(r.memory_id), r.status, r.content] for r in records
                if r.status != 'deleted'], pending=[p['id'] for p in app.memories(proposals=True)])


def setup(app, item, stack):
    from app.ai.reasoning.tasks import TaskState
    from scripts import evaluate_step7s5f as f
    key, family = item['id'], item['family']
    store, scheduler = app._store, app._l2.scheduler
    target = app._session(key)
    if family == 'juniper':
        source = app._session('workshop')
        if not source.revision:
            f.juniper(store, source, conflict=True)
    elif family == 'sequence':
        if key == 'project':
            f.juniper(store, app._session('workshop'), conflict=True)
            g2.append_exchange(app, 'launch', *item['quote'])
    elif family == 'cross':
        g2.append_exchange(app, key+'-source', *item['quote'])
    elif family in ('archive', 'invalid'):
        task, finding, *public = item['pair']
        job = f.publish(store, target, task, finding, public=public[0] if public else 'Result shared.',
                        deliver=family == 'archive')
        if family == 'invalid':
            app._host.restore_task_findings(target)
            scheduler.invalidate_result(target.profile_id, job.turn_id)
            assert not f.recover_findings(store, target, uuid4())
    elif 'editor' in item:
        source = key+'-source' if family in ('approved', 'delete') else key
        previous = None
        for text in item['editor']:
            turn, _ = g2.append_exchange(app, source, text, 'Okay.')
            draft = dict(session_id=source, source_turn_id=str(turn), text=text)
            if family == 'draft':
                app.stage_memory(draft)
            elif family == 'reject':
                try:
                    app.edit_memory(proposal=draft)
                except PermissionError:
                    assert app._memory_edit[1].outcome == 'approval_required'
                else:
                    raise AssertionError('unapproved edit')
            else:
                previous = app.edit_memory(previous, proposal=dict(draft, confirmed=True))[0]['id']
                if family == 'delete':
                    app.edit_memory(previous, delete=True)
                    from app.ai.memory.memory import JSONMemoryStore
                    from uuid import UUID
                    removed = JSONMemoryStore(store).get(UUID(previous), include_inactive=True)
                    assert removed.status == 'deleted' and removed.content is None
                    item['deleted'] = previous
    else:
        prior = g2.seed(app, item, {})
        if key == 'two':
            g2.seed(app, dict(id=key, family='cancelled', job='Compare lake cabin prices.'), {})
        if key == 'distant':
            for i in range(10):
                f.append(store, target, f'Note {i}', 'OK.')
        if family == 'ready':
            pin = uuid4()
            scheduler.pin_result(target.profile_id, prior, pin)
            stack.callback(scheduler.invalidate_result, target.profile_id, prior)
            stack.callback(scheduler.unpin_result, target.profile_id, prior, pin)
        elif prior and family != 'cancelled':
            stack.callback(app.task, key, prior, cancel=True)
        if family in ('running', 'loading'):
            # Only project a synthetic lifecycle instant. The underlying reserved work remains paused.
            jobs = scheduler.detached_jobs

            def snapshot(*args):
                return tuple(replace(j, status=TaskState[family.upper()]) if j.job_id == prior else j
                             for j in jobs(*args))
            stack.enter_context(patch.object(scheduler, 'detached_jobs', snapshot))


def state(app, key):
    session, entries = app._capture_session(key)
    jobs = app._l2.scheduler.detached_jobs(session.profile_id, session.conversation_id, session.created_at)
    edit = app._memory_edit
    receipt = edit[1] if edit and edit[0] == (session.conversation_id, session.created_at) else None
    return dict(memory=memory(app), revision=session.revision,
                receipt=asdict(receipt) if receipt else None,
                tasks=[[j.receipt_status, j.request.task] for j in jobs],
                transcript=[[e.role, e.text] for e in entries])


def run(app, item, out):
    from uuid import UUID
    key = item['id']
    with app._l2.scheduler.pause_background(cancellation=g2.CancellationToken(uuid4(), g2.Event())), ExitStack() as stack:
        with app._lock:
            initial = memory(app)
            with patch.object(app._store, '_clock', return_value=datetime(2026, 12, 10, tzinfo=timezone.utc)):
                setup(app, item, stack)
            before = state(app, key)
        row = g2.run_turn(app, key, item['user'], seed=g2.SEED)
        after = state(app, key)
        task = row['result'].get('task')
        if task:
            assert row['authorized']
            stopped = app.task(key, UUID(task['task_id']), cancel=True)
            assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
        assert not app.runtime_status()['l2']['loaded']
        assert before['memory'] == after['memory']
        assert after['transcript'][:len(before['transcript'])] == before['transcript']
        if row['result']['outcome'] == 'completed':
            assert after['transcript'][-1] == ['assistant', row['stream']]
            assert after['revision'] == before['revision'] + 1
        native = [e for e in row['trace'] if e['stage'] == 'native_input']
        text = native[0]['rendered_prompt']
        (out/(key+'.txt')).write_text(text)
        assert all(e['input_token_count'] + e['output_reservation'] <= 4096 for e in native)
        metrics = [p['metrics'] for p in app._host.delegation_status()['passes']]
        assert len(native) == len(metrics)
        return dict(case=key, fixture=item, initial=initial, before=before, after=after,
                    missing=[x for x in [item['user'], *item.get('need', ())] if x not in text],
                    excluded_present=[x for x in item.get('exclude', ()) if x in text],
                    sha256=native[0]['rendered_prompt_sha256'], route='guard' if row['guarded_repeat'] else row['route'],
                    admitted=bool(task), outcome=row['result']['outcome'], reply=row['stream'],
                    input=[e['input_token_count'] for e in native], reserve=[e['output_reservation'] for e in native],
                    sampled=[m.sampled_tokens for m in metrics], seconds=[round(m.total_seconds, 3) for m in metrics],
                    finish=[m.finish_reason for m in metrics])


def main(out, split, only):
    os.environ.update(AKANE_NEXT_DATA_DIR=str(out/'memory'), AKANE_DATA_DIR=str(out/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from scripts import evaluate_step7s5g4 as g4
    from app.ai.conversation import decisions, interaction as i
    from app.ai.inference.templates import _APPLICATION_CAPABILITIES
    policy, start = g4.preflight('L1')
    with g2.companion(out) as app:
        def count(text):
            return len(app._l1.model._llm.tokenize(text.encode(), add_bos=False, special=False))

        print('identity runtime capabilities routing synthesis', *map(count, (
            app._host.interaction._identity, i._GEMMA_RUNTIME_FACT, _APPLICATION_CAPABILITIES,
            decisions.TOKEN_DECISION_GUIDANCE, i._SELECTED_FINDING_GUIDANCE)), flush=True)
        for item in cases(split):
            if only and item['id'] not in only:
                continue
            policy.check(g4.mac_memory(), start, foreground=True)
            row = run(app, item, out)
            row.update(public_tokens=count(row['reply']), resource=asdict(g4.mac_memory()))
            g4.save(out/'results.jsonl', row)
            if split == 'project':
                continue
            with app._lock:
                app._host.switch_session(app._session_uuid('popup'))
                for session in app._store.list_sessions():
                    keep = ['popup']
                    if item['family'] == 'juniper' and item['id'] != 'applies':
                        keep.append('workshop')
                    if session.conversation_id not in [app._session_uuid(k) for k in keep]:
                        app._store.delete_session(session.conversation_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('split', choices=('history', 'dev', 'held', 'project'))
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    main(args.out.resolve(), args.split, args.only)
