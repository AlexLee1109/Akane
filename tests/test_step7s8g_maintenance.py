"""Fixed-clock admission through a real scheduler, capture, commit and cold reopen."""
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

from app.ai.inference.model import PreparedPrompt
from app.ai.memory.context import AutomaticContextPolicy
from app.ai.memory.maintenance import AutomaticContextManager
from app.ai.reasoning.scheduler import InferenceScheduler
from scripts import evaluate_step7s5b as b, evaluate_step7s5f as f


class SegmentFixture:
    model_path = Path('fixture')
    context_size = 2048

    def __init__(self):
        self.entered, self.release = Event(), Event()
        self.release.set()
        self.fail = False

    def prepare(self, messages, *, max_tokens):
        text = ' '.join(m.content for m in messages)
        return PreparedPrompt(messages, text, (0,) * (len(text) // 4), max_tokens)

    def stream(self, prompt, *, cancellation):
        self.entered.set()
        assert self.release.wait(3)
        cancellation.raise_if_cancelled()
        yield 'invalid' if self.fail else '{"text":"The user discussed a garden design."}'


@contextmanager
def manager(root, profile, cid, count=0):
    scheduler = InferenceScheduler()
    model = SegmentFixture()
    now = [0]
    with b.JSONContinuityStore(root, profile) as store:
        if count:
            session = store.create_session(cid)
            for index in range(count):
                f.append(store, session, f'Garden design {index}. ' + 'Consider blue planters. ' * 14, 'Tentative.')
        worker = AutomaticContextManager(store, model, scheduler, AutomaticContextPolicy(segment_exchanges=4),
                                         clock=lambda: now[0])
        def advance():
            with worker._condition:
                now[0] += 300
                return worker.check_periodic()
        try:
            worker.activate(store.get_session(cid))
            yield worker, model, advance
        finally:
            model.release.set()
            worker.close()
            scheduler.shutdown()


def test_quiet_backlog_drains_after_reopen_without_new_turns(tmp_path):
    profile, cid = uuid4(), uuid4()
    with manager(tmp_path, profile, cid, 17) as (worker, _, advance):
        assert advance() == 'scheduled'
        worker.wait_idle(timeout=3)
        assert worker.compactor.summaries.get_segments(cid).frontier == 4
    with manager(tmp_path, profile, cid) as (worker, model, advance):
        for end in (8, 12, 15):
            start = perf_counter()
            assert advance() == 'scheduled'
            worker.wait_idle(timeout=3)
            elapsed = (perf_counter() - start) * 1000
            assert worker.compactor.summaries.get_segments(cid).frontier == end
            print('remaining', 15-end, 'elapsed_ms', round(elapsed, 3))
            assert advance() == 'unchanged_revision'
        assert advance() == 'unchanged_revision'
        assert worker.periodic_status()['scheduled'] == 3
        assert [(s.start, s.end) for s in worker.compactor.summaries.get_segments(cid).segments] == [
            (0, 4), (4, 8), (8, 12), (12, 15)]


def test_preempted_job_resumes_after_quiet_window_but_failure_stays_held(tmp_path):
    profile, cid = uuid4(), uuid4()
    with manager(tmp_path, profile, cid, 10) as (worker, model, advance):
        model.release.clear()
        assert advance() == 'scheduled'
        assert model.entered.wait(2)
        assert advance() == 'busy'
        with worker.scheduler.pause_background(cancellation=b.TurnCancellationOwner().begin(uuid4()),
                                               drain_active=False):
            model.release.set()
            worker.wait_idle(timeout=3)
            assert worker.status(cid).state == 'cancelled'
            assert worker.compactor.summaries.get_segments(cid).frontier == 0
        assert advance() == 'unchanged_revision'
        assert advance() == 'scheduled'
        worker.wait_idle(timeout=3)
        assert worker.compactor.summaries.get_segments(cid).frontier == 4
        model.fail = True
        assert advance() == 'unchanged_revision'
        assert advance() == 'scheduled'
        worker.wait_idle(timeout=3)
        assert worker.status(cid).state == 'invalid_result'
        for _ in range(4):
            assert advance() == 'unchanged_revision'
        assert worker.compactor.summaries.get_segments(cid).frontier == 4
