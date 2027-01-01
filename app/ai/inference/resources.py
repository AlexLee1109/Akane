"""Local native admission, guarded construction and per-companion residency."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from functools import partial
import logging
from math import isfinite
import os
import re
import subprocess
from threading import Condition, Event, Lock, Thread, get_ident
from time import monotonic, time

from .cancellation import GenerationCancelled
from .model import ROLE_FAMILY, _EFFICIENT_LLAMA


_VM_RESERVE = 5 * 2**30
# Native K/V, recurrent, compute and transient allocations are separate from the mapped GGUF.
_COLD_LOAD_HEADROOM = 2**30
_QWEN_GGUF_BYTES = 5_680_522_464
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
    free_file_bytes: int | None = field(default=None, kw_only=True)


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


# Cold incremental pool declines on the checked local profiles, including
# sustained decode and foreground contention. See step7s8h/results.json.
OPTIMIZED_NATIVE_MEMORY = replace(
    UNIFIED_NATIVE_MEMORY, gemma_allocation_bytes=4608 * 2**20, qwen_allocation_bytes=6656 * 2**20,
)


@dataclass(frozen=True, slots=True)
class FileCoverage:
    """Capacity in free + file pages, including any resident portion exactly once."""
    eager_bytes: int = _QWEN_GGUF_BYTES
    demand_bytes: int = 0

    @property
    def required(self):
        return self.eager_bytes + self.demand_bytes


def qwen_coverage(profile, *, page_size):
    # Only called for a validated pair. The directory digest pins the untied
    # Q4_K table and adjacent tensors. Both shared edge pages remain eager.
    if not (profile and profile.reason == 'qualified' and profile.identity
            and profile.identity[2] == _QWEN_GGUF_BYTES and profile.outputs == 'last'
            and profile.lazy_input and profile.library_sha256 == _EFFICIENT_LLAMA
            and page_size == 16384):
        return FileCoverage()
    start, length = 845_339_872, 572_129_280
    interior = (start + length) // page_size - (start + page_size - 1) // page_size
    pages = (_QWEN_GGUF_BYTES + page_size - 1) // page_size
    # A 2304-byte row can straddle two pages. One context bounds direct
    # touches, not OS readahead or cache growth across multiple jobs.
    return FileCoverage((pages - interior) * page_size, 2048 * 2 * page_size)


def calibrated_host():
    try:
        host = subprocess.check_output(
            ['/usr/sbin/sysctl', '-n', 'hw.memsize', 'machdep.cpu.brand_string'],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return False
    return host == ['19327352832', 'Apple M3 Pro']


def local_native_memory(gemma_path, qwen_path, gemma_context, qwen_context):
    """Resolve the incremental allocations for the effective native artifacts."""
    gemma_size = gemma_path.stat().st_size
    policy = UNIFIED_NATIVE_MEMORY
    calibrated = calibrated_host()
    gemma = policy.gemma_allocation_bytes
    qwen = policy.qwen_allocation_bytes
    if not calibrated or (gemma_size, gemma_context) != (4_215_695_776, 4096):
        gemma = max(gemma, gemma_size + _COLD_LOAD_HEADROOM)
    if qwen_path is not None:
        qwen_size = qwen_path.stat().st_size
        if not calibrated or (qwen_size, qwen_context) != (_QWEN_GGUF_BYTES, 2048):
            qwen = max(qwen, qwen_size + _COLD_LOAD_HEADROOM)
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
        # Let CPython use posix_spawn for these fixed macOS utilities. Forking
        # a process with both weight mappings stalls every admission sample.
        # Python-created descriptors are non-inheritable by default.
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL,
                                       close_fds=False, timeout=2).strip()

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
        # File-backed pages already include speculative pages. This is a
        # second view of the same pool, never additional available memory.
        files = re.findall(r'^File-backed pages:\s+(\d+)\.$', stats, re.M)
        free_file = page_bytes * (int(dict(pool)['free']) + int(files[0])) if len(files) == 1 else None
        return MemoryReading(int(available[1]), pressure, float(swap[1]), page_bytes * int(pageouts[1]) / 2**20,
                             available_vm_bytes=page_bytes * sum(int(count) for _, count in pool),
                             free_file_bytes=free_file)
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


def check_resident_holder(path):
    """Only the current companion may have this mapping at paired admission."""
    try:
        result = subprocess.run(['/usr/sbin/lsof', '-t', str(path.resolve())], capture_output=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as error:
        raise L2ResourceError('Cannot confirm resident GGUF ownership.') from error
    if result.returncode or result.stderr.strip() or result.stdout.split() != [str(os.getpid()).encode()]:
        raise L2ResourceError('Resident GGUF ownership is uncertain.')


def guarded_l2_load(factory, cancellation, on_abort, *, model_path=None, read=mac_memory, clock=monotonic, seconds=20.0,
                    quiet_seconds=1.5, interval=0.4, admit=None, solo_floor=None, name='Qwen L2',
                    memory_policy=None, allocation_bytes=None, wait_for_reclaim=False, observe=None):
    """The native constructor observes the stop flag at its supported checkpoints."""
    finished, resource_stop = Event(), Event()
    deadline = clock() + seconds
    error = None
    entry_bytes = None

    def sample(stage):
        reading = read()
        if observe is not None:
            observe(stage, reading)
        return reading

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
    first = reading = sample('entry')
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
            reading = sample('reclaim')
        else:
            break
    baseline = reading
    if allocation_bytes is None:
        until = clock() + quiet_seconds
        while clock() < until:
            check_attempt()
            finished.wait(min(0.05, max(0, until - clock())))
        baseline = sample('quiet')
        check_quiet(first, baseline)
    check_attempt()

    def monitor():
        nonlocal error
        while not finished.wait(interval):
            try:
                check_attempt()
                check_loading(sample('monitor'))
            except Exception as failure:
                error = failure
                resource_stop.set()
                on_abort()
                return

    def cancelled():
        return resource_stop.is_set() or cancellation.cancelled or clock() >= deadline

    def checkpoint(boundary):
        check_attempt()
        reading = sample(boundary)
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
        check_loading(sample('ready'))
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
                          yield_background=None, on_interrupt=None, on_reclaim=None):
    """Stop the worker cooperatively if the local running envelope is crossed."""
    finished = Event()
    label = 'Resident Gemma' if foreground else 'Background inference'

    def inspect(reading):
        if memory_policy is not None:
            memory_policy.check(reading, baseline, minimum_vm_bytes=minimum_vm_bytes, foreground=foreground)
            if yield_background is not None and reading.pressure == 2:
                if on_reclaim:
                    on_reclaim(reading, 'pressure level 2')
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
                if on_interrupt:
                    on_interrupt(error)
                return

    try:
        baseline = read() if baseline is None else baseline
        try:
            inspect(baseline if foreground else read())
        except L2CapacityError as error:
            if on_reclaim and reclaim is not None:
                on_reclaim(baseline, str(error))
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


def load_model(factory, path, context_size, role, *, guard, cancellation=None, on_abort=None,
               exact_context=False, **options):
    """One role-checked native acquisition. Transfer ownership only after validation."""
    family = ROLE_FAMILY[role]

    def construct(cancelled=None):
        hooks = {} if cancelled is None else {'load_cancelled': cancelled}
        model = factory(path, context_size=context_size, **hooks)
        try:
            if model.architecture != family:
                raise ValueError(f'Expected {family} metadata, found {model.architecture!r}.')
            if exact_context and model.context_size != context_size:
                raise ValueError(f'Expected {context_size} context positions, found {model.context_size!r}.')
            return model
        except BaseException:
            model.close()
            raise

    if guard is None:
        return construct()
    return guard(construct, cancellation, on_abort, model_path=path, **options)


class Residency(str, Enum):
    UNLOADED = 'unloaded'
    LOADING = 'loading'
    ABORTING = 'aborting'
    READY = 'ready'
    UNLOADING = 'unloading'
    UNLOAD_FAILED = 'unload_failed'


class DeviceTurns:
    """Serialize the two native owners. Never hold the condition during native work."""

    def __init__(self):
        self._condition = Condition()
        self._owner = None
        self._requested = False
        self._waiting = 0
        self._failed = False

    def request(self, active):
        # Cover gaps between Gemma calls through the durable turn commit.
        with self._condition:
            self._requested = active
            self._condition.notify_all()

    def _check(self, token):
        if self._failed:
            raise L2ResourceError('Device synchronization failed. Restart the local runtime.')
        token.raise_if_cancelled()

    def _release(self, synchronize):
        failed = True
        try:
            if synchronize is not None:
                synchronize()
            failed = False
        finally:
            with self._condition:
                self._failed |= failed
                self._owner = None
                self._condition.notify_all()

    @contextmanager
    def lease(self, token=None, synchronize=None, *, foreground=False):
        # Only owner-side teardown can enter after cancellation or a failed fence.
        with self._condition:
            self._waiting += int(foreground)
            try:
                while self._owner is not None or (token and not foreground and (self._waiting or self._requested)):
                    if token is not None:
                        self._check(token)
                    self._condition.wait(0.05)
                if token is not None:
                    self._check(token)
                self._owner = get_ident()
            finally:
                self._waiting -= int(foreground)
                self._condition.notify_all()
        try:
            yield
        finally:
            self._release(synchronize)

    def checkpoint(self, token, synchronize):
        """Fence Qwen before yielding. Even cancellation unwinds on the original owner."""
        with self._condition:
            if self._owner != get_ident():
                raise L2ResourceError('Worker lost its native execution lease.')
            self._check(token)
            if not (self._requested or self._waiting):
                return
        # Keep the lease if this fails. The outer finally fences and releases it.
        try:
            synchronize()
        except BaseException:
            with self._condition:
                self._failed = True
            raise
        with self._condition:
            self._owner = None
            self._condition.notify_all()
            while self._owner is not None or (
                    (self._requested or self._waiting) and not token.cancelled and not self._failed):
                self._condition.wait(0.05)
            self._owner = get_ident()
            self._check(token)


class LazyL2:
    architecture = 'qwen35'

    def __init__(self, path, context_size, idle_seconds, load, *, clock=monotonic, retry_seconds=60,
                 idle_health_check=None, turns=None, verify_release=False):
        self.model_path = path
        self.context_size = context_size
        self.idle_seconds = idle_seconds
        self._load, self._clock, self._retry_seconds = load, clock, retry_seconds
        self.idle_health_check = idle_health_check
        self.verify_release = verify_release
        self.turns = turns
        self._lock = Lock()
        self._model = None
        self._state = Residency.UNLOADED
        self._retry_after = None
        self._failure = None
        self._load_cancellation = None
        self._cold_starts = self._warm_starts = 0
        self._last_load_seconds = self._last_unload_reason = None

    @property
    def ready(self):
        with self._lock:
            return self._state == Residency.READY

    def require_cold_start_available(self):
        with self._lock:
            if self._state not in (Residency.UNLOADED, Residency.READY):
                raise L2ResourceError('L2 has an incomplete native lifecycle operation.')
            if self._retry_after is not None and self._clock() < self._retry_after:
                raise L2ResourceError('L2 is cooling down after a failed cold start.')

    def acquire(self, cancellation, mark_aborting):
        cancellation.raise_if_cancelled()
        started = self._clock()
        with self._lock:
            if self._state == Residency.READY:
                self._warm_starts += 1
                return self._model
            if self._state != Residency.UNLOADED:
                raise RuntimeError('L2 is unavailable after an incomplete lifecycle operation.')
            if self._retry_after is not None and started < self._retry_after:
                raise L2ResourceError('L2 is cooling down after a failed cold start.')
            self._cold_starts += 1
            self._load_cancellation = None
            self._state = Residency.LOADING

        def on_abort():
            with self._lock:
                self._state = Residency.ABORTING
            mark_aborting()

        try:
            model = self._load(cancellation, on_abort)
        except GenerationCancelled as error:
            origin = getattr(error.cause, 'origin', 'cancelled')
            with self._lock:
                self._load_cancellation = origin
                self._failure = None
                if origin == 'native_resource_guard':
                    self._failure = f'Qwen L2 construction cancelled by {origin}.'
                    self._retry_after = self._clock() + self._retry_seconds
            raise
        except Exception as error:
            failure = (str(error) if isinstance(error, L2ResourceError) else
                       f'Qwen L2 initialization failed ({type(error).__name__}).')
            with self._lock:
                self._failure = failure
                self._retry_after = self._clock() + self._retry_seconds
            raise L2ResourceError(failure) from error
        else:
            # A successfully guarded model can serve another job if this task was
            # cancelled just after initialization. No cancelled task uses it.
            with self._lock:
                self._model = model
                self._state = Residency.READY
                self._failure = self._retry_after = None
            cancellation.raise_if_cancelled()
            return model
        finally:
            with self._lock:
                self._last_load_seconds = self._clock() - started
                if self._state in (Residency.LOADING, Residency.ABORTING):
                    self._state = Residency.UNLOADED

    def synchronize(self):
        # Worker thread only. A failed borrow may have no native object.
        if self._model is not None:
            self._model.synchronize()

    def unload(self, reason):
        with self._lock:
            model = self._model
            if model is None:
                return
            if self._state == Residency.UNLOADING:
                raise L2ResourceError('Qwen L2 release already in progress.')
            self._state = Residency.UNLOADING
            self._last_unload_reason = reason
        try:
            with self.turns.lease() if self.turns else nullcontext():
                model.close()
                if self.verify_release:
                    check_model_holders(self.model_path)
        except Exception:
            with self._lock:
                self._failure = 'Qwen L2 shutdown failed.'
                self._state = Residency.UNLOAD_FAILED
            raise
        else:
            with self._lock:
                self._model = None
                self._state = Residency.UNLOADED

    def generation_metrics(self):
        """Read Python-side telemetry only; never acquire a native inference slot."""
        with self._lock:
            return self._model is not None, getattr(self._model, 'last_metrics', None)

    def snapshot(self):
        with self._lock:
            return {'lifecycle_state': self._state.value, 'loaded': self._model is not None,
                    'cold_start_count': self._cold_starts, 'warm_start_count': self._warm_starts,
                    'last_load_seconds': self._last_load_seconds, 'last_unload_reason': self._last_unload_reason,
                    'last_load_cancellation': self._load_cancellation,
                    'idle_unload_seconds': self.idle_seconds, 'last_load_failure': self._failure}


class LocalResidency:
    """Share the host condition for phase transitions, never a native execution slot."""

    def __init__(self, condition, policy):
        self._lock = condition
        self.policy = policy
        self.overlap = False
        self.adaptive = False
        self.experimental = False
        self.capacity_reason = None
        self.turns = None
        self.decision = ('idle', 'no_lease')
        self.last_reading = None
        self.baseline = None  # Accessed by the L2 lease owner, cleared after drain.
        self.phase = 'ready'
        self.retry_after = 0.0
        self.coverage = FileCoverage()
        self.profile = None
        self._record_lock = Lock()
        self._reserved = False
        self.admission = {}
        self._trial_coverage = False  # Qualification harness only, never a runtime preference.

    def _record(self, **fields):
        with self._record_lock:
            self.admission = dict(self.admission, updated_at=time(), **fields)

    def observe_load(self, stage, reading):
        if stage == 'monitor':
            self._record(load_monitor=asdict(reading))
        else:
            self._record(load_stage=stage, load_reading=asdict(reading))

    def _sample(self, reading, baseline):
        def delta(value, start):
            if all(type(n) in (int, float) and isfinite(n) for n in (value, start)):
                return value - start

        self._record(reading=asdict(reading), swap_delta_mib=delta(reading.swap_mib, baseline.swap_mib),
                     pageout_delta_mib=delta(reading.pageout_mib, baseline.pageout_mib))

    def _foreground_reclaim(self, reading, reason):
        self._record(foreground_trigger=reason, foreground_reading=asdict(reading), reclaim_at=time())

    @contextmanager
    def guard_foreground(self, token, scheduler, *, synchronize=None):
        if not self.overlap:
            scheduler = None
        reclaim = partial(scheduler.reclaim_for_foreground, token) if scheduler else None
        # Reclaim can wait for Qwen teardown. Do it before taking device permission.
        with guard_sequential_work(token, read=mac_memory, memory_policy=self.policy,
                                   foreground=True, reclaim=reclaim, on_reclaim=self._foreground_reclaim,
                                   yield_background=scheduler.request_foreground_reclaim if scheduler else None):
            with self.turns.lease(token, synchronize, foreground=True) if self.turns else nullcontext():
                yield

    def parked(self):
        with self._lock:
            return self.phase == 'background'

    def retry_due(self):
        # The host checks shutdown and reset under the same condition.
        return self.phase == 'restore_failed' and monotonic() >= self.retry_after

    def _worker_read(self):
        self.last_reading = mac_memory()
        self._sample(self.last_reading, self.baseline or self.last_reading)
        return self.last_reading

    def _interrupted(self, error):
        self.decision = ('interrupted', str(error))
        self._record(interruption=str(error), interrupted_at=time(), decision=self.decision)

    def restore(self, worker_path, load, install):
        model = None
        try:
            check_model_holders(worker_path)
            model = load()
            with self._lock:
                if install(model):
                    model = None
        except Exception as error:
            _LOG.warning('Gemma restoration failed (%s): %s', type(error).__name__, error)
            with self._lock:
                self.phase = 'restore_failed'
                self.retry_after = monotonic() + 5.0
        finally:
            try:
                if model is not None:
                    model.close()
            except Exception:
                with self._lock:
                    self.phase = 'release_failed'
                raise
            finally:
                with self._lock:
                    if self.phase == 'restoring':
                        self.phase = 'stopped'
                    self._lock.notify_all()

    @contextmanager
    def worker_lease(self, owner, cancellation, *, foreground_path, park, detach, restore, require_overlap=False):
        # One scheduler-owned Qwen slot per companion. Claim before sampling,
        # keep through unwind, and never hold the condition across native work.
        with self._lock:
            if self._reserved:
                raise L2ResourceError('Qwen admission already reserved.')
            self.admission = dict(started_at=time(), request=str(cancellation.turn_id), role='L2',
                                  model=owner.model_path.name, reserved=True,
                                  profile=getattr(self.profile, 'reason', None),
                                  library=getattr(self.profile, 'library_sha256', None),
                                  reserve_bytes=self.policy.running_reserve_bytes,
                                  post_weights_bytes=self.policy.cold_load_allowance_bytes)
            self._reserved = True
        try:
            with self._admit(owner, cancellation, foreground_path=foreground_path, park=park,
                             detach=detach, restore=restore, require_overlap=require_overlap):
                yield
        except L2ResourceError as error:
            self._record(failure=str(error))
            raise
        except BaseException as error:
            self._record(failure=type(error).__name__)
            raise
        finally:
            with self._lock:
                self._reserved = False
                self._record(reserved=False, released_at=time(), decision=self.decision,
                             fallback=self.capacity_reason, foreground=self.phase, resident_at_release=owner.ready,
                             cancellation=getattr(cancellation.cause, 'origin', None))

    @contextmanager
    def _admit(self, owner, cancellation, *, foreground_path, park, detach, restore, require_overlap):
        """Admit an independent pair or lend the protected slot to the worker."""
        started = monotonic()
        self.last_reading = None
        self.decision = ('blocked', 'admission')
        self.capacity_reason = None
        try:
            owner.require_cold_start_available()
            cancellation.raise_if_cancelled()
        except GenerationCancelled:
            self.decision = ('idle', 'cancelled')
            raise
        except L2ResourceError as error:
            self.decision = ('refused', str(error))
            raise
        policy = self.policy
        cold = not owner.ready
        protected = not self.overlap
        paired_load = cold and self.experimental and not protected
        coverage = self.coverage if self._trial_coverage else FileCoverage()
        self._record(cold=cold, foreground=self.phase, resident_at_entry=not cold,
                     allocation_bytes=policy.qwen_allocation_bytes if cold else 0,
                     file_required=coverage.required if paired_load else 0,
                     eager_bytes=self.coverage.eager_bytes if paired_load else 0,
                     demand_bytes=self.coverage.demand_bytes if paired_load else 0)
        try:
            if protected and require_overlap:
                raise L2CapacityError('Concurrent admission unavailable. Foreground remains resident.')
            if self.turns or self.experimental:
                check_resident_holder(foreground_path)
                if cold:
                    check_model_holders(owner.model_path)
                else:
                    check_resident_holder(owner.model_path)
            if cold:
                self.baseline = None
            elif not protected and self.baseline is None:
                raise L2ResourceError("Resident Qwen has no paging baseline.")
            reading = self._worker_read()
            checked = monotonic()
            self._record(entry=asdict(reading), checked_at=time())
            baseline = reading if cold or protected else self.baseline
            if protected:
                policy.check(reading, baseline)
            else:
                # Independent capacity view. Resident file pages are already
                # in this counter, so never subtract cached weights again.
                if paired_load and (type(reading.free_file_bytes) is not int
                                    or type(reading.available_vm_bytes) is not int
                                    or not 0 <= reading.free_file_bytes <= reading.available_vm_bytes):
                    raise L2ResourceError('Invalid counters for free and file-backed memory.')
                try:
                    policy.check(reading, baseline, entry=cold,
                                 allocation_bytes=policy.qwen_allocation_bytes if cold else 0)
                    if paired_load and reading.free_file_bytes < coverage.required:
                        raise L2CapacityError(
                            f'Concurrent Qwen requires {coverage.required} bytes in free and file-backed pages. '
                            f'Observed {reading.free_file_bytes} bytes.')
                except L2CapacityError as error:
                    # Only the initial incremental pool test may change a cold lease's mode.
                    if require_overlap or not (cold and self.adaptive):
                        raise
                    policy.check(reading, baseline)
                    self.capacity_reason = str(error)
                    protected = True
        except L2ResourceError as error:
            self.decision = ('refused', str(error))
            if self.overlap:
                owner.unload('resource_pressure')
                self.baseline = None
            raise
        if not protected:
            mode = 'simultaneous' if self.experimental else 'cooperative' if self.turns else 'independent'
            self.decision = (mode, 'cold' if cold else 'warm')
            self.baseline = baseline
            admitted = monotonic()
            self._record(decision=self.decision, admitted_at=time(), admission_seconds=admitted-started,
                         policy_seconds=admitted-checked)
            try:
                with guard_sequential_work(cancellation, read=self._worker_read, memory_policy=policy, baseline=baseline,
                                           on_interrupt=self._interrupted):
                    with self.turns.lease(cancellation, owner.synchronize) if self.turns else nullcontext():
                        yield
            except L2ResourceError as error:
                self._interrupted(error)
                raise
            finally:
                if self.decision[0] == 'interrupted' or (
                        cancellation.cause and cancellation.cause.origin == 'native_resource_guard'):
                    owner.unload('resource_pressure')
            return
        if not cold:
            raise L2ResourceError('Protected handoff requires an unloaded worker.')
        self.decision = ('protected', 'incremental_capacity' if self.overlap else 'sequential')
        self.baseline = None

        deadline = monotonic() + 20.0
        cancellation.raise_if_cancelled()
        check_model_holders(owner.model_path)
        with self._lock:
            owner.require_cold_start_available()
            model = park(cancellation, deadline)
            self.phase = 'releasing'
            self._record(parked_at=time(), decision=self.decision, fallback=self.capacity_reason)
        try:
            model.close()
            with self._lock:
                detach()
            check_model_holders(foreground_path, name='Gemma L1')
        except BaseException:
            with self._lock:
                self.phase = 'release_failed'
            raise
        with self._lock:
            self.phase = 'background'
            self.baseline = baseline if self.adaptive else None
        try:
            with guard_sequential_work(cancellation, read=self._worker_read, memory_policy=self.policy,
                                       baseline=self.baseline, on_interrupt=self._interrupted):
                with self.turns.lease(cancellation, owner.synchronize) if self.turns else nullcontext():
                    yield
        finally:
            try:
                self.baseline = None
                owner.unload('foreground_handoff')
            except BaseException:
                with self._lock:
                    self.phase = 'release_failed'
                raise
            restore()

    def pair_healthy(self):
        try:
            self.policy.check(self._worker_read(), self.baseline)
        except L2ResourceError as error:
            self._interrupted(error)
            return False
        return True
