from dataclasses import replace
import os
from unittest.mock import patch

import pytest

from app import config, session
from app.ai.inference import resources
from app.ai.inference.model import NativeProfile


def test_only_verified_pair_reprices_incremental_costs(monkeypatch):
    with patch.dict(os.environ, clear=True):
        monkeypatch.setattr(config, '_local_secrets', None)
        settings = config.load_settings({'NEXT_L2_CONCURRENT': True})
    monkeypatch.setattr(resources, 'calibrated_host', lambda: True)
    g = NativeProfile('on', 'on', 'qualified', (1, 2, 4215695776, 3, 4), 'last', 'last')
    q = NativeProfile('auto', 'auto', 'qualified', (5, 6, 5680522464, 7, 8), 'last', 'last')
    base = resources.UNIFIED_NATIVE_MEMORY

    def resolve(l1=g, l2=q, cfg=settings, policy=base):
        return session._profile_memory(policy, session._pair_blocker(cfg, l1, l2), l1, l2)

    assert resolve() == replace(base, gemma_allocation_bytes=4608 << 20, qwen_allocation_bytes=6656 << 20)
    assert resolve(l1=replace(g, outputs='stock')) is base
    assert resolve(l2=replace(q, reason='unsupported_binding')) is base
    assert resolve(l2=replace(q, identity=None)) is base
    assert resolve(cfg=replace(settings, next_l2_context_size=4096)) is base
    custom = replace(base, running_reserve_bytes=3 << 30)
    assert resolve(policy=custom) is custom
    monkeypatch.setattr(resources, 'calibrated_host', lambda: False)
    assert resolve() is base


@pytest.mark.parametrize('role,floor', [('gemma', 6144), ('qwen', 8192)])
def test_repriced_entry_keeps_emergency_guards(role, floor):
    policy = resources.OPTIMIZED_NATIVE_MEMORY
    allocation = getattr(policy, role + '_allocation_bytes')
    baseline = resources.MemoryReading(50, 1, 0, 0, available_vm_bytes=floor << 20)
    policy.check(baseline, baseline, allocation_bytes=allocation, entry=True)
    with pytest.raises(resources.L2CapacityError):
        resources.UNIFIED_NATIVE_MEMORY.check(baseline, baseline, entry=True,
            allocation_bytes=getattr(resources.UNIFIED_NATIVE_MEMORY, role + '_allocation_bytes'))
    for change in [dict(available_vm_bytes=(floor << 20) - 1), dict(available=9), dict(pressure=2),
                   dict(swap_mib=0.1), dict(pageout_mib=9), dict(pageout_mib=float('nan'))]:
        with pytest.raises(resources.L2ResourceError):
            policy.check(replace(baseline, **change), baseline, allocation_bytes=allocation, entry=True)
    policy.check(replace(baseline, available_vm_bytes=1536 << 20), baseline)
