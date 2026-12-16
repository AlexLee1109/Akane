"""Controlled synthetic Qwen trials using the 7S3 scheduler and production native guards."""

import argparse
from contextlib import closing, ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

import llama_cpp
from app.ai.reasoning.findings import QUALIFIED_REASONING_TOKENS, validated_finding
from app.ai.reasoning.reasoning import NativeBackgroundExecutor
from app.ai.background.l2_memory import check_model_holders, guarded_l2_load, guard_sequential_work, local_native_memory, mac_memory
from app.ai.reasoning.scheduler import InferenceScheduler
from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DetachedBinding, ReasoningContext, ReasoningMemory
from app.ai.conversation.cancellation import CancellationSignal, CancellationToken
from app.ai.conversation.native import NativeModel
from app.ai.reasoning.tasks import BackgroundLimits, QUALIFIED_FINDING_TOKENS, PRODUCTION_AUTODELEGATION_LIMITS
from app.ai.provenance import SourceAttribution
from app.core.config import SETTINGS


def request_for(case, profile):
    turn, conversation = uuid4(), uuid4()
    task = case['task']

    def record(text, owner='user', key=None):
        return ContextRecord(text, (SourceAttribution(owner, f'{key or uuid4()}:{owner}'),))

    context = ReasoningContext(
        recent=(record(case['earlier']), record('Understood.', 'l1')) if 'earlier' in case else (),
        memories=(ReasoningMemory(uuid4(), record(case['memory']), None),) if 'memory' in case else (),
    )
    return DelegationRequest(
        turn, conversation, turn, task, snapshot=ContextSnapshot(conversation, profile_id=profile),
        source_context=(record(task, key=turn),), source_turn_id=turn, session_created_at=datetime.now(timezone.utc),
        reasoning_context=context, detached=DetachedBinding(uuid4(), sha256(task.encode()).hexdigest(), context.sources),
    )


def trial(model, scheduler, case, bounds, seed, policy, read, baseline, cancel):
    profile = uuid4()
    request = request_for(case, profile)
    job = request.request_id
    worker = NativeBackgroundExecutor(profile, model, scheduler, automatic_limits=bounds,
                                             deliberate=True, bounded_reasoning=True)
    execute, generate = worker.execute, model._llm.generate
    times = {}
    model.seed = seed

    def guarded(request, *, cancellation):
        times['start'] = monotonic()
        with guard_sequential_work(cancellation, read=read, memory_policy=policy, baseline=baseline):
            return execute(request, cancellation=cancellation)

    def observe(*args, **kwargs):
        phase = 'final' if 'grammar' in kwargs else 'private'
        times[phase] = monotonic()
        with closing(generate(*args, **kwargs)) as stream:
            if cancel and phase == 'private':
                next(stream)
                times['cancel'] = monotonic()
                scheduler.cancel_background(profile, job)
                return
            yield from stream

    start = monotonic()
    with patch.object(worker, 'execute', guarded), patch.object(model._llm, 'generate', observe):
        scheduler.submit_background(profile, request, worker, budget_seconds=bounds.max_seconds, reserve=True)
        scheduler.publish_reserved(profile, job, queue_seconds=PRODUCTION_AUTODELEGATION_LIMITS.wait_seconds)
        result = scheduler.wait_result(profile, job, timeout=bounds.max_seconds + 25)
    end = monotonic()
    payload = result.payload
    finding = (validated_finding(request, payload, bounds.max_result_chars)
               if payload and payload.status == 'completed' else None)
    row = dict(status=result.status.value, error=result.error or (payload.error if payload else None),
               finding=finding.text if finding else None, queue=times['start']-start, total=end-times['start'])
    if result.cancellation_cause:
        row['cancel_origin'] = result.cancellation_cause.origin
    if cancel:
        row['cancel_s'] = end-times['cancel']
        assert not finding and result.status.value == 'CANCELLED'
    if worker.last_prompt:
        m = model.last_metrics
        data = json.loads(worker.last_prompt.messages[-1].content)
        assert data['task'] == case['task']
        row.update(input=m.prompt_tokens, private=m.reasoning_tokens, final=m.finding_tokens,
                   boundary=m.reasoning_boundary, finish=m.finish_reason, tps=m.decode_tokens_per_second,
                   evidence=all(case[k] in worker.last_prompt.text for k in ('memory', 'earlier') if k in case))
        if 'final' in times:
            row.update(private_s=times['final']-times['private'], final_s=m.generator_exit_monotonic-times['final'])
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['dev', 'held'])
    parser.add_argument('only', nargs='*')
    parser.add_argument('--seed', type=int, default=84121)
    parser.add_argument('--cancel', action='store_true')
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())[args.split]
    paths = dict(SETTINGS.model_files())
    for role, path in paths.items():
        check_model_holders(path, name=role)
    size = SETTINGS.next_l2_context_size
    policy = local_native_memory(paths['L1'], paths['L2'], SETTINGS.next_l1_context_size, size)
    assert SETTINGS.qualified_local_l2 and SETTINGS.deliberate_l2 and not SETTINGS.next_l2_concurrent
    bounds = BackgroundLimits(PRODUCTION_AUTODELEGATION_LIMITS.prompt_tokens, QUALIFIED_FINDING_TOKENS,
                                     PRODUCTION_AUTODELEGATION_LIMITS.result_characters, SETTINGS.l2_execution_seconds)
    readings = []

    def read():
        readings.append(mac_memory())
        return readings[-1]

    token = CancellationToken(uuid4(), CancellationSignal('matrix'))
    with ExitStack() as stack:
        # Use the pre-load baseline for every job. The guard must signal the
        # scheduler's active token, including when pageouts span multiple jobs.
        baseline = read()
        policy.check(baseline, baseline, allocation_bytes=policy.qwen_allocation_bytes, entry=True)
        model = guarded_l2_load(lambda stop: NativeModel(paths['L2'], context_size=size, load_cancelled=stop),
                                token, lambda: None, model_path=paths['L2'], read=read, memory_policy=policy,
                                allocation_bytes=policy.qwen_allocation_bytes)
        stack.callback(model.close)
        scheduler = InferenceScheduler(prioritize_tasks=True)
        stack.callback(scheduler.shutdown)
        print(llama_cpp.__version__, model.device, model.load_seconds, size, QUALIFIED_REASONING_TOKENS,
              bounds, policy.qwen_entry_bytes, args.seed, flush=True)
        for key in args.only or cases:
            token.raise_if_cancelled()
            row = trial(model, scheduler, cases[key], bounds, args.seed, policy, read, baseline, args.cancel)
            print(json.dumps(dict(case=key, **row), ensure_ascii=False), flush=True)
            policy.check(read(), baseline)
            if row['status'] == 'CANCELLED' and not args.cancel:
                raise RuntimeError('Worker cancelled. Stopping this batch.')
    check_model_holders(paths['L2'])
    print('min pool, max pressure, peak swap and pageout growth (MiB)', min(r.available_vm_bytes for r in readings),
          max(r.pressure for r in readings), max(r.swap_mib for r in readings)-readings[0].swap_mib,
          readings[-1].pageout_mib-readings[0].pageout_mib)


if __name__ == '__main__':
    main()
