"""Offline checks on the existing owner, including release failures."""
from dataclasses import replace
from pathlib import Path
import threading
from unittest.mock import Mock
import pytest

from app.ai.inference import resources as r

policy = r.UNIFIED_NATIVE_MEMORY
healthy = r.MemoryReading(10, 1, 0, 0, available_vm_bytes=policy.qwen_entry_bytes)


@pytest.mark.parametrize('allocation',[policy.gemma_allocation_bytes, policy.qwen_allocation_bytes,
                                       policy.cold_load_allowance_bytes, 0])
def test_inclusive_floor(allocation):
    limit = policy.required_bytes(allocation)
    args = dict(allocation_bytes=allocation,entry=allocation>policy.cold_load_allowance_bytes)
    policy.check(replace(healthy,available_vm_bytes=limit), healthy, **args)
    with pytest.raises(r.L2CapacityError):
        policy.check(replace(healthy,available_vm_bytes=limit-1), healthy, **args)


@pytest.mark.parametrize('changes',[dict(pressure=2),dict(swap_mib=.01),dict(pageout_mib=8.01)])
def test_foreground_only(changes):
    now = replace(healthy,**changes)
    policy.check(now,healthy,foreground=True)
    for opts in ({},{'foreground':True,'entry':True},
                 {'foreground':True,'allocation_bytes':policy.cold_load_allowance_bytes}):
        with pytest.raises(r.L2ResourceError):
            policy.check(now,healthy,**opts)


@pytest.mark.parametrize('changes',[dict(available=9),dict(pressure=True),dict(pageout_mib=float('nan')),
    dict(available_vm_bytes=None),dict(pageout_mib=32.01),dict(swap_mib=32.01)])
def test_even_foreground_fails(changes):
    with pytest.raises(r.L2ResourceError):
        policy.check(replace(healthy,**changes),healthy,foreground=True)


@pytest.mark.parametrize('result',[OSError(),Mock(returncode=1,stdout=b'',stderr=b'?'),
                                   Mock(returncode=0,stdout=b'41',stderr=b'')])
def test_holders(monkeypatch,result):
    probe = Mock(side_effect=result) if isinstance(result,Exception) else Mock(return_value=result)
    monkeypatch.setattr(r.subprocess,'run',probe)
    with pytest.raises(r.L2ResourceError):
        r.check_model_holders(Path('absent'))


@pytest.mark.parametrize('failure',['G','Q','holder'])
def test_no_unsafe_transfer(monkeypatch,failure):
    monkeypatch.setattr(r,'mac_memory',lambda:healthy)
    monkeypatch.setattr(r,'check_model_holders',
        Mock(side_effect=[None,r.L2ResourceError('unknown') if failure=='holder' else None]))
    slot = r.LocalResidency(threading.Condition(),policy)
    # An unloaded worker is required before the protected release sequence.
    model, owner, restore = Mock(), Mock(ready=False), Mock()
    if failure!='holder':
        (model.close if failure=='G' else owner.unload).side_effect = RuntimeError('failed release')
    entered = False
    with pytest.raises(RuntimeError,match='unknown|failed release'):
        with slot.worker_lease(owner,Mock(),foreground_path=None,park=lambda *_:model,
                               detach=Mock(),restore=restore):
            entered = True
    assert entered == (failure=='Q')
    assert slot.phase=='release_failed'
    restore.assert_not_called()


def test_unmatched_large_files(monkeypatch):
    monkeypatch.setattr(r.subprocess,'check_output',lambda *a,**kw:'0\nunknown')
    path = Mock()
    path.stat.return_value.st_size = 9*2**30
    other = r.local_native_memory(path,path,8192,4096)
    assert other.gemma_allocation_bytes == other.qwen_allocation_bytes == 10*2**30
    assert other.running_reserve_bytes==policy.running_reserve_bytes
