"""Host pressure checks for local native loading and execution."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import logging
from math import isfinite
import re
import subprocess
from threading import Event, Thread
from time import monotonic


_VM_RESERVE = 5 * 2**30
# Native K/V, recurrent, compute and transient allocations are separate from the mapped GGUF.
_COLD_LOAD_HEADROOM = 2**30
_LOG = logging.getLogger(__name__)


class L2ResourceError(RuntimeError):
    pass


class L2CapacityError(L2ResourceError):
    pass


class L2LoadTimeout(L2ResourceError):
    def __init__(self, deadline):
        self.deadline_monotonic = deadline
        super().__init__('The L2 cold-start deadline expired.')


@dataclass(frozen=True, slots=True)
class MemoryReading:
    available: int
    pressure: int
    swap_mib: float
    pageout_mib: float
    available_vm_bytes: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class NativeMemoryPolicy:
    gemma_allocation_bytes: int
    qwen_allocation_bytes: int
    running_reserve_bytes: int
    cold_load_allowance_bytes: int
    entry_available_percent: int
    running_available_percent: int
    swap_limit_mib: int
    pageout_limit_mib: int
    foreground_swap_limit_mib: int = 32
    foreground_pageout_limit_mib: int = 32

    @property
    def gemma_entry_bytes(self):
        return self.required_bytes(self.gemma_allocation_bytes)

    @property
    def qwen_entry_bytes(self):
        return self.required_bytes(self.qwen_allocation_bytes)

    def required_bytes(self, *allocations):
        return self.running_reserve_bytes + sum(allocations)

    def check(self, reading, baseline, *, allocation_bytes=0, minimum_vm_bytes=None, entry=False, foreground=False):
        pool = reading.available_vm_bytes
        counters = (reading.swap_mib, reading.pageout_mib, baseline.swap_mib, baseline.pageout_mib)
        if (type(reading.available) is not int or not 0 <= reading.available <= 100
                or type(reading.pressure) is not int or type(pool) is not int or pool <= 0
                or any(type(n) not in (int, float) or not isfinite(n) or n < 0 for n in counters)
                or reading.pageout_mib < baseline.pageout_mib):
            raise L2ResourceError('Required macOS memory counters are invalid or reset.')
        resident_foreground = foreground and not entry and not allocation_bytes
        if reading.pressure not in ((1, 2) if resident_foreground else (1,)):
            raise L2ResourceError(f'Unsafe macOS memory pressure level {reading.pressure} for this inference phase.')
        floor = self.entry_available_percent if entry else self.running_available_percent
        if reading.available < floor:
            message = f'Available memory is {reading.available}%, below the {floor}% floor.'
            raise (L2CapacityError if resident_foreground else L2ResourceError)(message)
        _check_paging(reading, baseline,
                      swap_limit=self.foreground_swap_limit_mib if resident_foreground else self.swap_limit_mib,
                      pageout_limit=self.foreground_pageout_limit_mib if resident_foreground else self.pageout_limit_mib)
        minimum = max(minimum_vm_bytes or 0, self.required_bytes(allocation_bytes))
        if pool < minimum:
            raise L2CapacityError(f'Native memory policy requires {minimum} bytes in the VM pool. Observed {pool} bytes.')


UNIFIED_NATIVE_MEMORY = NativeMemoryPolicy(
    gemma_allocation_bytes=5632 * 2**20,
    qwen_allocation_bytes=7680 * 2**20,
    running_reserve_bytes=1536 * 2**20,
    # Remaining native buffers at the post-weights checkpoint. This is
    # covered by each cold allocation estimate, not added to cold entry.
    cold_load_allowance_bytes=512 * 2**20,
    entry_available_percent=10,
    running_available_percent=10,
    swap_limit_mib=0,
    pageout_limit_mib=8,
)


def local_native_memory(gemma_path, qwen_path, gemma_context, qwen_context):
    """Resolve the incremental allocations for the effective native artifacts."""
    sizes = (gemma_path.stat().st_size, qwen_path.stat().st_size)
    try:
        host = subprocess.check_output(
            ['/usr/sbin/sysctl', '-n', 'hw.memsize', 'machdep.cpu.brand_string'],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        host = []
    policy = UNIFIED_NATIVE_MEMORY
    calibrated = host == ['19327352832', 'Apple M3 Pro']
    gemma = policy.gemma_allocation_bytes
    qwen = policy.qwen_allocation_bytes
    if not calibrated or (sizes[0], gemma_context) != (4_215_695_776, 4096):
        gemma = max(gemma, sizes[0] + _COLD_LOAD_HEADROOM)
    if not calibrated or (sizes[1], qwen_context) != (5_680_522_464, 2048):
        qwen = max(qwen, sizes[1] + _COLD_LOAD_HEADROOM)
    if (gemma, qwen) == (policy.gemma_allocation_bytes, policy.qwen_allocation_bytes):
        return policy
    return replace(policy, gemma_allocation_bytes=gemma, qwen_allocation_bytes=qwen)


@dataclass(frozen=True, slots=True)
class _LoadCancellation:
    cancelled: Callable[[], bool]
    checkpoint: Callable[[str], None]

    def __call__(self):
        return self.cancelled()


def mac_memory() -> MemoryReading:
    def query(*args):
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=2).strip()

    try:
        available = re.search(r'free percentage:\s*(\d+)%', query('/usr/bin/memory_pressure', '-Q'))
        pressure_text, swap_text = query('/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level',
                                         'vm.swapusage').splitlines()
        pressure = int(pressure_text)
        swap = re.search(r'used\s*=\s*([\d.]+)M', swap_text)
        stats = query('/usr/bin/vm_stat')
        page_size = re.search(r'page size of (\d+) bytes', stats)
        pageouts = re.search(r'^Pageouts:\s+(\d+)\.', stats, re.M)
        pool = re.findall(r'^Pages (free|active|inactive|speculative):\s*(\d+)\.$', stats, re.M)
        if not (available and swap and page_size and pageouts and len(pool) == len(dict(pool)) == 4):
            raise ValueError('Incomplete memory readings.')
        page_bytes = int(page_size[1])
        return MemoryReading(int(available[1]), pressure, float(swap[1]), page_bytes * int(pageouts[1]) / 2**20,
                             available_vm_bytes=page_bytes * sum(int(count) for _, count in pool))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise L2ResourceError('Required macOS memory counters are unavailable.') from error


def check_memory(reading, baseline, *, floor, swap_limit, pageout_limit=128):
    if reading.pressure not in (0, 1) or reading.available < floor:
        raise L2ResourceError(f'Memory admission requires normal OS pressure and at least {floor}% available.')
    _check_paging(reading, baseline, swap_limit=swap_limit, pageout_limit=pageout_limit)


def _check_paging(reading, baseline, *, swap_limit, pageout_limit):
    swap, pageouts = reading.swap_mib - baseline.swap_mib, reading.pageout_mib - baseline.pageout_mib
    if swap > swap_limit:
        raise L2ResourceError(f'Host swap increased by {swap:.2f} MiB, above the {swap_limit} MiB limit.')
    if pageouts > pageout_limit:
        raise L2ResourceError(f'Host pageouts increased by {pageouts:.2f} MiB, above the {pageout_limit} MiB limit.')


def check_model_holders(path, *, name='Qwen'):
    try:
        result = subprocess.run(['/usr/sbin/lsof', '-t', str(path.resolve())], capture_output=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as error:
        raise L2ResourceError(f'Could not check the {name} GGUF for existing holders.') from error
    if result.returncode != 1 or result.stdout.strip() or result.stderr.strip():
        raise L2ResourceError(f'The {name} GGUF is in use or exclusive cold-load access is uncertain.')


def guarded_l2_load(factory, cancellation, on_abort, *, model_path=None, read=mac_memory, clock=monotonic, seconds=20.0,
                    quiet_seconds=1.5, interval=0.4, admit=None, solo_floor=None, name='Qwen L2',
                    memory_policy=None, allocation_bytes=None, wait_for_reclaim=False):
    """The native constructor observes the stop flag at its supported checkpoints."""
    finished, resource_stop = Event(), Event()
    deadline = clock() + seconds
    error = None
    entry_bytes = None

    def check_attempt():
        cancellation.raise_if_cancelled()
        if error is not None:
            raise error
        if clock() >= deadline:
            raise L2LoadTimeout(deadline)

    def check_quiet(first, reading):
        if memory_policy is None:
            check_memory(reading, first, floor=31 if admit is None else 6, swap_limit=64)
        else:
            memory_policy.check(reading, first, minimum_vm_bytes=entry_bytes,
                                allocation_bytes=allocation_bytes or 0, entry=True)
        if admit is not None:
            admit(first, reading)
        if memory_policy is None and entry_bytes is not None:
            check_pool(reading, entry_bytes)

    def check_pool(reading, required):
        available = reading.available_vm_bytes
        if type(available) is not int:
            raise L2ResourceError(f'{name} could not read the VM pool.')
        if available < required:
            raise L2CapacityError(f'{name} requires {required} bytes in the VM pool. Observed {available} bytes.')

    def check_loading(reading):
        if memory_policy is not None:
            memory_policy.check(reading, first)
            return
        check_memory(reading, baseline, floor=6, swap_limit=256)
        if entry_bytes is not None:
            check_pool(reading, _VM_RESERVE)

    check_attempt()
    if model_path is not None:
        if name == 'Qwen L2':
            check_model_holders(model_path)
        else:
            check_model_holders(model_path, name=name)
        if allocation_bytes is None and (admit is None or memory_policy is not None):
            try:
                weight_bytes = model_path.stat().st_size
            except OSError as error:
                raise L2ResourceError('Could not size the Qwen GGUF for memory admission.') from error
            if memory_policy is None:
                entry_bytes = weight_bytes + _COLD_LOAD_HEADROOM + _VM_RESERVE
            else:
                entry_bytes = weight_bytes + memory_policy.cold_load_allowance_bytes + memory_policy.running_reserve_bytes
    if solo_floor is not None:
        entry_bytes = max(entry_bytes or 0, solo_floor)
    reclaim_deadline = clock() + quiet_seconds if wait_for_reclaim else clock()
    first = reading = read()
    while True:
        check_attempt()
        try:
            check_quiet(first, reading)
        except L2CapacityError:
            remaining = reclaim_deadline - clock()
            if remaining <= 0:
                raise
            finished.wait(min(0.1, remaining))
            check_attempt()
            reading = read()
        else:
            break
    baseline = reading
    if allocation_bytes is None:
        until = clock() + quiet_seconds
        while clock() < until:
            check_attempt()
            finished.wait(min(0.05, max(0, until - clock())))
        baseline = read()
        check_quiet(first, baseline)
    check_attempt()

    def monitor():
        nonlocal error
        while not finished.wait(interval):
            try:
                check_attempt()
                check_loading(read())
            except Exception as failure:
                error = failure
                resource_stop.set()
                on_abort()
                return

    def cancelled():
        return resource_stop.is_set() or cancellation.cancelled or clock() >= deadline

    def checkpoint(boundary):
        check_attempt()
        reading = read()
        if boundary == 'model_params':
            check_quiet(first, reading)
        elif boundary == '_model':
            # The context, KV cache, and compute buffers have yet to be allocated.
            memory_policy.check(reading, first, allocation_bytes=memory_policy.cold_load_allowance_bytes)
        else:
            check_loading(reading)
        check_attempt()

    stop = cancelled if memory_policy is None else _LoadCancellation(cancelled, checkpoint)
    watcher = Thread(target=monitor, name='akane-l2-load-guard', daemon=True)
    watcher.start()
    model = None
    try:
        try:
            model = factory(stop)
        except Exception:
            check_attempt()  # A native abort can be reported as a constructor error.
            raise
        check_attempt()
        check_loading(read())
    except BaseException:
        if model is not None:
            model.close()
        raise
    finally:
        finished.set()
        watcher.join()
    try:
        check_attempt()  # Include any monitor failure observed during the final sample.
    except BaseException:
        model.close()
        raise
    return model


@contextmanager
def guard_sequential_work(cancellation, *, read=mac_memory, interval=0.4, memory_policy=None,
                          minimum_vm_bytes=None, baseline=None, foreground=False, reclaim=None,
                          yield_background=None):
    """Stop the worker cooperatively if the local running envelope is crossed."""
    finished = Event()
    label = 'Resident Gemma' if foreground else 'Background inference'

    def inspect(reading):
        if memory_policy is not None:
            memory_policy.check(reading, baseline, minimum_vm_bytes=minimum_vm_bytes, foreground=foreground)
            if yield_background is not None and reading.pressure == 2:
                yield_background()
            return
        check_memory(reading, baseline, floor=6, swap_limit=256)
        if reading.available_vm_bytes is None or reading.available_vm_bytes < _VM_RESERVE:
            raise L2ResourceError('Local work crossed the native running reserve.')

    def monitor():
        while not finished.wait(interval):
            try:
                inspect(read())
            except L2ResourceError as error:
                _LOG.warning('%s stopped by native memory guard: %s', label, error)
                cancellation._signal.set('native_resource_guard')
                return

    try:
        baseline = read() if baseline is None else baseline
        try:
            inspect(baseline if foreground else read())
        except L2CapacityError:
            if reclaim is None or not reclaim():
                raise
            inspect(read())
    except L2ResourceError as error:
        _LOG.warning('%s rejected by native memory guard: %s', label, error)
        raise
    cancellation.raise_if_cancelled()
    watcher = Thread(target=monitor, name='akane-inference-memory-guard', daemon=True)
    watcher.start()
    try:
        yield
        if not foreground:
            cancellation.raise_if_cancelled()
            inspect(read())
    finally:
        finished.set()
        watcher.join()
    cancellation.raise_if_cancelled()
