"""Worker threads for partitioned execution (POSIX threads via libc).

Mojo 1.1's standard library has no thread pool, so jobs run on threads
created with `pthread_create` through the C FFI. There is no new dependency:
libc provides pthreads on Linux and macOS.

A job is a self-contained value implementing `Job`: it owns (reference-counted)
copies of its inputs and writes only its own outputs, so no locking is
needed. `run_jobs` runs every job, the last one on the calling thread, joins
the others, and re-raises the first worker error on the caller (errors cannot
unwind across threads). Shared column buffers are safe to read concurrently:
their reference counts are atomic and they are never mutated while shared.

Threads come from one process-wide budget of `DATAFRAME_THREADS` - 1
helpers, shared by every `run_jobs` call and `Pool` round, nested or
concurrent, so the setting is a limit on threads running jobs (#390).

`worker_count` sizes a kernel's tasks: one per thread (`DATAFRAME_THREADS`,
1 disables parallelism, else the physical core count), up to one per
vector of `STANDARD_VECTOR_SIZE` rows. A vector is the unit every kernel
processes rows in, so a task never holds less than one: an input of a
few vectors runs as that many tasks, and one of a vector or less on the
calling thread alone.

An algorithm that runs several rounds of jobs -- a sort's run pass and then
its merge rounds -- would pay that creation cost once per round. `Pool`
creates the threads once and wakes them for each round instead, which is
about twenty times cheaper per round. Its workers are **joined when the
pool is released**, which is the whole design: a pool that outlives the
work, holding threads parked until the process exits, crashes on the way
out. Under `mojo run` the JIT frees the compiled code while those threads
are still parked in it -- reproducibly, about one run in three -- and there
is no point at which Mojo code can run at process exit to join them first
(`atexit` is not a dynamic symbol under glibc, and a `__cxa_atexit` handler
crashes under the JIT even with no threads involved). So a pool is scoped
to the operation that creates it and never becomes process-wide. See #103.
"""
from std.atomic import Atomic
from std.ffi import _get_global, external_call
from std.memory import Layout, OwnedPointer, Pointer, alloc
from std.os import getenv
from std.time import perf_counter_ns
from std.reflection import reflect
from std.sys import num_performance_cores, num_physical_cores, size_of, stderr

from .storage.allocation import check_memory
from .trace import trace_path

from .vector.types import STANDARD_VECTOR_SIZE

# pthread_mutex_t and pthread_cond_t are opaque and platform-sized (up to 64
# bytes on the platforms built for); over-allocating is harmless.
comptime _SYNC_BYTES = 128

# How long a worker spins watching for the next round before parking on the
# condition variable. Parking is what a pool is supposed to do between
# rounds, and it turned out to be the whole problem: waking 31 workers from
# `pthread_cond_wait` costs enough that a sort's run round took 21 ms
# against the 12 ms it takes when each round creates its own threads. The
# rounds of one operation arrive within microseconds of each other, so a
# worker that spins first catches the next round without a park/wake pair
# at all, and the same round costs 11.3 ms. Measured knee: 200,000 is too
# short (21 ms), 1,000,000 is enough, and beyond that nothing improves.
# A pool is scoped to one operation, so this only ever burns a core during
# that operation's own serial gaps, and never while the process is idle.
comptime _SPIN_LIMIT = 2_000_000


def _performance_core_count() -> Int:
    """Physical cores, using the performance cluster on heterogeneous Macs."""
    return max(1, num_performance_cores())


def _pool_spin_limit(participants: Int) -> Int:
    """Park when spinning would compete with workers that need CPU time."""
    var cores = _performance_core_count()
    # M1 (4P+4E), Mojo 1.2: at 8 workers, 1M-row merge sort improves
    # 49 -> 43 ms with no spin; at 16, 100k rows improve 27 -> 3 ms.
    # Four workers still benefit from spinning (3.7 -> 3.1 ms).
    # Threadripper and M1 sweeps: docs/design/worker-calibration.md (#273).
    return 0 if participants > cores else _SPIN_LIMIT


def _budget_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
    pointer.unsafe_write(Atomic[Int64](0))
    return pointer.unsafe_bitcast[NoneType]()


def _budget_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    # Never freed: a worker of another operation may still decrement it
    # while the process exits.
    pass


def _helpers() -> ref[MutAnyOrigin] Atomic[Int64]:
    """Helper threads running jobs right now, across the whole process."""
    var address = _get_global[
        "DATAFRAME_HELPER_THREADS", _budget_init, _budget_keep
    ]()
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )[]


def _reserve_helpers(wanted: Int) -> Int:
    """Claim up to `wanted` helper threads from the process-wide budget.

    The budget is `configured_workers() - 1` helpers: with the thread that
    asks, never more than `DATAFRAME_THREADS` threads run jobs at once
    (#390). A job that starts jobs of its own -- a grouped reduce inside a
    hash bucket -- therefore gets helpers only if others are idle, and
    otherwise runs its jobs on its own thread.
    """
    if wanted <= 0:
        return 0
    return _reserve_from(
        Int(Pointer(to=_helpers())), configured_workers() - 1, wanted
    )


def _reserve_from(budget: Int, limit: Int, wanted: Int) -> Int:
    """`_reserve_helpers` against a budget counter already looked up (at
    address `budget`), with `limit` helpers in all."""
    ref helpers = Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=budget
    )[]
    var busy = helpers.load()
    while True:
        var granted = min(Int64(wanted), Int64(limit) - busy)
        if granted <= 0:
            return 0
        if helpers.compare_exchange(busy, busy + granted):
            return Int(granted)


def _release_helpers(count: Int):
    if count > 0:
        _ = _helpers().fetch_sub(Int64(count))


trait Job(Deinitable, Movable):
    """Work for one thread; raise to report failure to `run_jobs`."""

    def run(mut self) raises:
        ...


comptime _Entry = def(Int) thin abi("C") -> Int


struct _Slot[J: Job](Movable):
    var job: Self.J
    var failed: Bool
    var message: String

    def __init__(out self, var job: Self.J):
        self.job = job^
        self.failed = False
        self.message = ""

    def run(mut self):
        try:
            self.job.run()
        except e:
            self.failed = True
            self.message = String(e)

    def into_job(deinit self) -> Self.J:
        return self.job^


def _entry[J: Job](address: Int) abi("C") -> Int:
    Pointer[_Slot[J], MutAnyOrigin](unsafe_from_address=address)[].run()
    return 0


struct _Task(Copyable, Movable):
    """One slot to run, as a function pointer and the slot's address, so a
    worker can run it without knowing the job type."""

    var entry: Int
    var argument: Int

    def __init__(out self, entry: Int, argument: Int):
        self.entry = entry
        self.argument = argument

    def run(self):
        var entry = Pointer(to=self.entry).unsafe_bitcast[_Entry]()[]
        _ = entry(self.argument)


struct _Shared(Movable):
    """Pool state the workers read. Lives at a fixed heap address for as
    long as any worker might touch it."""

    var mutex: Array[UInt8, _SYNC_BYTES]
    var cond: Array[UInt8, _SYNC_BYTES]
    # Bumped under the mutex to wake sleeping workers for the next round.
    var generation: Atomic[Int64]
    # The current round: the address of its List[_Task], its length, and how
    # many tasks have finished. Both are published before `generation` is
    # bumped, and a worker reads them only after observing that bump, so it
    # cannot see a half-published round or a length left over from the last
    # one. (PR #114 read a plain `count` after claiming from a counter and
    # dropped exactly one task per hang.)
    var tasks: Atomic[Int64]
    var count: Atomic[Int64]
    # The next task to claim for a dynamically scheduled round. Static rounds
    # deliberately avoid touching this counter: their equally sized work is
    # faster with fixed striding (see `_run_share`).
    var next: Atomic[Int64]
    var done: Atomic[Int64]
    # Workers that have left the current round. `done` counts only tasks;
    # this barrier keeps a late waking worker from reading a cleared list.
    var arrived: Atomic[Int64]
    # 0 is a fixed share, 1 claims a completed list, and 2 receives tasks
    # while the caller is still producing them.
    var mode: Atomic[Int64]
    # A produced round has no more tasks once this is set. It is separate
    # from `stopping`, which tears the pool down for good.
    var closed: Atomic[Int64]
    # Set once, at release, to let parked workers return instead of waiting.
    var stopping: Atomic[Int64]
    var threads: Int
    # Workers taking part in the current round: the first `participants`
    # by index. The rest arrive at once, as the budget had no room for them.
    var participants: Atomic[Int64]
    var spin_limit: Int

    def __init__(out self):
        self.mutex = Array[UInt8, _SYNC_BYTES](fill=0)
        self.cond = Array[UInt8, _SYNC_BYTES](fill=0)
        self.generation = Atomic[Int64](0)
        self.tasks = Atomic[Int64](0)
        self.count = Atomic[Int64](0)
        self.next = Atomic[Int64](0)
        self.done = Atomic[Int64](0)
        self.arrived = Atomic[Int64](0)
        self.mode = Atomic[Int64](0)
        self.closed = Atomic[Int64](0)
        self.stopping = Atomic[Int64](0)
        self.threads = 0
        self.participants = Atomic[Int64](0)
        self.spin_limit = _SPIN_LIMIT

    def _mutex(self) -> Int:
        return Int(self.mutex.unsafe_ptr())

    def _cond(self) -> Int:
        return Int(self.cond.unsafe_ptr())

    def _run_share(mut self, index: Int, participants: Int):
        """Run this participant's tasks: index, index + P, index + 2P, ...

        Statically, not by claiming from a shared counter. A counter shares
        work dynamically, which sounds better and measured much worse: the
        calling thread never parks, so it starts claiming while the workers
        are still waking, and with one long task per participant it takes a
        second task before a worker takes its first. A sort's run round --
        32 tasks of about 12 ms -- went from 12 ms to 23 ms that way, which
        is one task's time against two. Rounds here are cut into equal
        pieces by `partitions`, so a fixed share per participant is both
        balanced and free of any claiming at all.

        Both fields are read after the caller published them and bumped the
        generation this worker just observed, so neither can be stale.
        """
        var count = Int(self.count.load())
        ref tasks = Pointer[List[_Task], MutAnyOrigin](
            unsafe_from_address=Int(self.tasks.load())
        )[]
        var i = index
        while i < count:
            tasks[i].run()
            _ = self.done.fetch_add(1)
            i += participants

    def _run_claim(mut self):
        """Claim coarse, uneven tasks until this round has none left.

        This is intentionally separate from `_run_share`: a claim counter
        gives a stalled worker's remaining work to another participant, but
        costs more than static striding for the small, even sort tasks that
        motivated the pool.
        """
        var count = Int(self.count.load())
        ref tasks = Pointer[List[_Task], MutAnyOrigin](
            unsafe_from_address=Int(self.tasks.load())
        )[]
        while True:
            var i = Int(self.next.fetch_add(1))
            if i >= count:
                return
            tasks[i].run()
            _ = self.done.fetch_add(1)

    def _run_produced(mut self):
        """Claim tasks published by the producer, parking between submits."""
        while True:
            _ = external_call["pthread_mutex_lock", Int32](self._mutex())
            while (
                self.next.load() >= self.count.load()
                and self.closed.load() == 0
            ):
                _ = external_call["pthread_cond_wait", Int32](
                    self._cond(), self._mutex()
                )
            if self.next.load() >= self.count.load():
                _ = external_call["pthread_mutex_unlock", Int32](self._mutex())
                return
            var i = Int(self.next.load())
            self.next.store(Int64(i + 1))
            var tasks = Pointer[_Task, MutAnyOrigin](
                unsafe_from_address=Int(self.tasks.load())
            )
            var task = tasks.unsafe_offset(i)[].copy()
            _ = external_call["pthread_mutex_unlock", Int32](self._mutex())
            task.run()
            _ = self.done.fetch_add(1)


def _worker(argument: Int) abi("C") -> Int:
    # `argument` points at a (shared address, participant index) pair.
    var pair = Pointer[Int, MutAnyOrigin](unsafe_from_address=argument)
    var address = pair[]
    var index = Pointer[Int, MutAnyOrigin](
        unsafe_from_address=argument + size_of[Int]()
    )[]
    ref shared = Pointer[_Shared, MutAnyOrigin](unsafe_from_address=address)[]
    var seen = Int64(0)
    while True:
        # Spin before parking. Rounds arrive back to back -- a sort's merge
        # rounds are one after another -- and a parked worker takes long
        # enough to wake that the calling thread, which never parked, claims
        # several tasks and runs them one after another in the meantime. That
        # is what makes a round cost more than the longest task in it.
        var spins = 0
        while (
            spins < shared.spin_limit
            and shared.generation.load() == seen
            and shared.stopping.load() == 0
        ):
            spins += 1
        if shared.generation.load() == seen and shared.stopping.load() == 0:
            _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
            while (
                shared.generation.load() == seen and shared.stopping.load() == 0
            ):
                _ = external_call["pthread_cond_wait", Int32](
                    shared._cond(), shared._mutex()
                )
            _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())
        if shared.stopping.load() != 0:
            return 0
        seen = shared.generation.load()
        var participants = Int(shared.participants.load())
        if index < participants:
            if shared.mode.load() == 1:
                shared._run_claim()
            elif shared.mode.load() == 2:
                shared._run_produced()
            else:
                shared._run_share(index, participants + 1)
            # Done with this round: the reservation made for this worker
            # is returned as soon as its share is.
            _release_helpers(1)
        _ = shared.arrived.fetch_add(1)


struct _ProducedJobs[J: Job](Movable):
    """A fixed-capacity job list a caller fills while a pool consumes it.

    `submit` publishes only after both the slot and its type-erased task are
    in their preallocated lists. Holding the pool mutex during that short
    append makes the list headers safe to inspect from a worker and provides
    the release point for the published count.
    """

    var address: Int
    var slots: List[_Slot[Self.J]]
    var tasks: List[_Task]
    var capacity: Int
    var started: Bool
    var finished: Bool
    var helpers: Int

    def __init__(out self, capacity: Int):
        self.helpers = 0
        self.address = 0
        self.slots = List[_Slot[Self.J]](capacity=capacity)
        self.tasks = List[_Task](capacity=capacity)
        self.capacity = capacity
        self.started = False
        self.finished = False

    def _shared(mut self) -> ref[MutAnyOrigin] _Shared:
        return Pointer[_Shared, MutAnyOrigin](
            unsafe_from_address=self.address
        )[]

    def _begin(mut self, address: Int):
        self.address = address
        self.started = address != 0
        if not self.started:
            return
        ref shared = self._shared()
        self.helpers = _reserve_helpers(shared.threads)
        if self.helpers == 0:
            # Every helper is busy: run each job as it is submitted.
            self.started = False
            return
        shared.participants.store(Int64(self.helpers))
        _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
        shared.tasks.store(Int64(Int(self.tasks.unsafe_ptr())))
        shared.count.store(0)
        shared.next.store(0)
        shared.done.store(0)
        shared.arrived.store(0)
        shared.closed.store(0)
        shared.mode.store(2)
        _ = shared.generation.fetch_add(1)
        _ = external_call["pthread_cond_broadcast", Int32](shared._cond())
        _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())

    def submit(mut self, var job: Self.J) raises:
        """Publish one job. Jobs are returned in submit order after finish."""
        if self.finished:
            raise Error("cannot submit to a finished producer")
        if len(self.slots) >= self.capacity:
            raise Error("produced job capacity exceeded")
        if not self.started:
            self.slots.append(_Slot[Self.J](job^))
            self.slots[len(self.slots) - 1].run()
            return
        ref shared = self._shared()
        _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
        self.slots.append(_Slot[Self.J](job^))
        var entry: _Entry = _entry[Self.J]
        var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
        self.tasks.append(
            _Task(
                entry_address,
                Int(Pointer(to=self.slots[len(self.slots) - 1])),
            )
        )
        shared.count.store(Int64(len(self.tasks)))
        _ = external_call["pthread_cond_broadcast", Int32](shared._cond())
        _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())

    def _close(mut self):
        if self.finished:
            return
        if not self.started:
            self.finished = True
            return
        ref shared = self._shared()
        _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
        shared.closed.store(1)
        _ = external_call["pthread_cond_broadcast", Int32](shared._cond())
        _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())
        # After publishing EOF, the producer can decode unclaimed work.
        shared._run_produced()
        while shared.done.load() < shared.count.load():
            _ = external_call["sched_yield", Int32]()
        while shared.arrived.load() < Int64(shared.threads):
            _ = external_call["sched_yield", Int32]()
        shared.count.store(0)
        shared.tasks.store(0)
        # Each participating worker returned its own reservation.
        self.helpers = 0
        self.finished = True

    def finish(mut self) raises -> List[Self.J]:
        """Drain workers, re-raise the first error, and return submitted jobs."""
        self._close()
        for t in range(len(self.slots)):
            if self.slots[t].failed:
                raise Error(self.slots[t].message)
        var jobs = List[Self.J](capacity=len(self.slots))
        self.slots.reverse()
        while len(self.slots) > 0:
            jobs.append(self.slots.pop().into_job())
        return jobs^

    def __deinit__(deinit self):
        # A scanner may raise before EOF. Close and drain before destroying
        # slots so no worker can retain a pointer into this producer.
        self._close()


struct Pool(Movable):
    """Worker threads reused across rounds, for the life of one operation.

    Create one where several rounds of jobs are about to run, call `run` per
    round, and `release` when done -- which joins every worker. Nothing may
    outlive `release`, so a pool must not be stored anywhere that survives
    the call that made it; see the module docstring for why.
    """

    var address: Int
    # Thread ids, kept beside the pool so `release` can join them.
    var _ids: List[UInt64]
    # Own the state and argument pairs until every worker has been joined.
    # Their heap addresses remain stable when the pool is moved.
    var _shared: Optional[OwnedPointer[_Shared]]
    var _args: List[Int]
    # While a crew runs (`Crew`), the pool starts no threads: its rounds go
    # to the crew, at most this many threads at once (0: not on a crew).
    var _on_crew: Int

    def __init__(out self, workers: Int):
        """Start `workers` - 1 threads; the caller is the remaining worker.
        Inside an operation running a crew, no threads are started: rounds
        run on the crew's threads, which stay warm from one stage to the
        next (a thread that slept through a stage starts the next one at a
        low clock), and a produced round starts the threads then."""
        self.address = 0
        self._ids = List[UInt64]()
        self._shared = None
        self._args = List[Int]()
        self._on_crew = 0
        if workers <= 1:
            return
        if _current_crew().load() != 0:
            self._on_crew = workers
            return
        self._start(workers)

    def _start(mut self, workers: Int):
        var storage = OwnedPointer(_Shared())
        var pointer = storage.ptr()
        var address = Int(pointer)
        var arguments = List[Int](length=2 * (workers - 1), fill=0)
        var args = Int(arguments.unsafe_ptr())
        var pair_bytes = 2 * size_of[Int]()
        ref shared = pointer[]
        shared.spin_limit = _pool_spin_limit(workers)
        _ = external_call["pthread_mutex_init", Int32](shared._mutex(), 0)
        _ = external_call["pthread_cond_init", Int32](shared._cond(), 0)
        var entry: _Entry = _worker
        var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
        var threads = List[UInt64](length=workers - 1, fill=0)
        var started = 0
        for t in range(workers - 1):
            var slot = args + t * pair_bytes
            Pointer[Int, MutAnyOrigin](unsafe_from_address=slot)[] = address
            Pointer[Int, MutAnyOrigin](
                unsafe_from_address=slot + size_of[Int]()
            )[] = t
            var rc = external_call["pthread_create", Int32](
                Int(threads.unsafe_ptr()) + 8 * t,
                0,
                entry_address,
                slot,
            )
            if rc != 0:
                break
            started += 1
        # Written after the last create, so a worker's participant count is
        # the number that actually started. No worker reads it before the
        # first round, which cannot begin until this returns.
        shared.threads = started
        self.address = address
        self._shared = storage^
        self._args = arguments^
        self._ids = threads^

    def workers(self) -> Int:
        """Threads started, not counting the caller."""
        if self.address == 0:
            return max(0, self._on_crew - 1)
        return Pointer[_Shared, MutAnyOrigin](
            unsafe_from_address=self.address
        )[].threads

    def run_produced[J: Job](mut self, mut jobs: _ProducedJobs[J]):
        """Start a produced round; call `submit` while discovering work."""
        if self._on_crew > 1 and self.address == 0:
            self._start(self._on_crew)
            self._on_crew = 0
        jobs._begin(self.address if self.workers() > 0 else 0)

    def run[J: Job](mut self, mut jobs: List[J], *, claim: Bool = False) raises:
        """Run one round of jobs, returning them with their results.

        Same contract as `run_jobs`: jobs come back in the order given, and
        the first error in job order is re-raised once the round has
        finished. With no workers, every job runs on the caller. `claim`
        dynamically schedules coarse, uneven jobs; the default preserves the
        static shares used by sort's fine, balanced rounds. The memory
        limit is checked before the round (`check_memory`).
        """
        if len(jobs) == 0:
            return
        check_memory()
        if len(jobs) > 1 and in_shared_task():
            # One task's share of a schedule's event: the jobs run here.
            for j in range(len(jobs)):
                jobs[j].run()
            return
        if len(jobs) > 1:
            _trace_nested[J]()
        if self.address == 0 and self._on_crew > 1:
            _run_jobs(jobs, self._on_crew)
            return
        var slots = List[_Slot[J]](capacity=len(jobs))
        while len(jobs) > 0:
            slots.append(_Slot[J](jobs.pop(0)))

        if self.workers() == 0 or len(slots) == 1:
            for t in range(len(slots)):
                slots[t].run()
        else:
            ref shared = Pointer[_Shared, MutAnyOrigin](
                unsafe_from_address=self.address
            )[]
            var entry: _Entry = _entry[J]
            var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
            var tasks = List[_Task](capacity=len(slots))
            for t in range(len(slots)):
                tasks.append(_Task(entry_address, Int(Pointer(to=slots[t]))))
            var helpers = _reserve_helpers(min(shared.threads, len(slots) - 1))
            shared.participants.store(Int64(helpers))
            shared.tasks.store(Int64(Int(Pointer(to=tasks))))
            shared.count.store(Int64(len(tasks)))
            shared.next.store(0)
            shared.done.store(0)
            shared.arrived.store(0)
            shared.closed.store(0)
            shared.mode.store(Int64(1 if claim else 0))
            _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
            _ = shared.generation.fetch_add(1)
            _ = external_call["pthread_cond_broadcast", Int32](shared._cond())
            _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())
            if claim:
                shared._run_claim()
            else:
                # The caller takes the last share, as run_jobs has it run the
                # last job itself.
                shared._run_share(helpers, helpers + 1)
            while shared.done.load() < Int64(len(tasks)):
                _ = external_call["sched_yield", Int32]()
            while shared.arrived.load() < Int64(shared.threads):
                _ = external_call["sched_yield", Int32]()
            # Close the round before opening the next: a late claimant must
            # see an empty round, never a half-published one.
            shared.count.store(0)
            shared.tasks.store(0)
            shared.mode.store(0)
            # Each participating worker returned its own reservation.
            # `tasks` and `slots` must outlive every worker's use of them.
            _ = tasks^

        for t in range(len(slots)):
            if slots[t].failed:
                raise Error(slots[t].message)
        while len(slots) > 0:
            jobs.append(slots.pop(0).into_job())

    def release(mut self):
        """Wake every worker to return, join them, and free the state.

        Joining is what keeps a pool safe: no thread of this pool is alive
        once this returns, so nothing of ours is parked in JIT-compiled code
        when the process exits. Idempotent.
        """
        if self.address == 0:
            return
        ref shared = Pointer[_Shared, MutAnyOrigin](
            unsafe_from_address=self.address
        )[]
        _ = external_call["pthread_mutex_lock", Int32](shared._mutex())
        shared.stopping.store(1)
        _ = external_call["pthread_cond_broadcast", Int32](shared._cond())
        _ = external_call["pthread_mutex_unlock", Int32](shared._mutex())
        for t in range(shared.threads):
            _ = external_call["pthread_join", Int32](self._ids[t], 0)
        _ = external_call["pthread_mutex_destroy", Int32](shared._mutex())
        _ = external_call["pthread_cond_destroy", Int32](shared._cond())
        self.address = 0
        self._shared = None
        self._args = List[Int]()

    def __deinit__(deinit self):
        """A pool that goes out of scope still joins its workers, so a raise
        on the way out cannot leak threads into process exit."""
        self.release()


struct _Claims(Movable):
    """A completed job list that a fixed number of threads share: each takes
    the next unclaimed slot until none are left."""

    var slots: Int
    var stride: Int
    var count: Int
    var entry: Int
    var next: Atomic[Int64]
    # Jobs finished, for a caller that waits on crew threads (`_Crew`).
    var done: Atomic[Int64]

    def __init__(out self, slots: Int, stride: Int, count: Int, entry: Int):
        self.slots = slots
        self.stride = stride
        self.count = count
        self.entry = entry
        self.next = Atomic[Int64](0)
        self.done = Atomic[Int64](0)

    def run(mut self):
        var entry = Pointer(to=self.entry).unsafe_bitcast[_Entry]()[]
        while True:
            var i = Int(self.next.fetch_add(1))
            if i >= self.count:
                return
            _ = entry(self.slots + i * self.stride)
            _ = self.done.fetch_add(1)


def _claim_worker(address: Int) abi("C") -> Int:
    Pointer[_Claims, MutAnyOrigin](unsafe_from_address=address)[].run()
    # Out of work: give the thread back to the budget now, not when the
    # round ends, so a job still running can start helpers of its own.
    _release_helpers(1)
    return 0


def _helper_entry[J: Job](address: Int) abi("C") -> Int:
    """`_entry` for a helper thread that runs one job, then returns itself
    to the budget."""
    Pointer[_Slot[J], MutAnyOrigin](unsafe_from_address=address)[].run()
    _release_helpers(1)
    return 0


# --- crew: helper threads for the run_jobs calls of one operation -------
#
# `run_jobs` starts threads for each call and joins them before returning, about
# 15-35 us a thread. A query can make hundreds of calls, most of them a few jobs
# inside a stream's batch, so for a query of a few milliseconds starting threads
# would be a large share of its time. A crew is a set of threads started once
# for an operation -- `LazyFrame.collect` -- that every `run_jobs` call inside
# it posts its jobs to instead. When the operation ends it is parked for the
# next one (`Crew.release`). A call made while no crew is running borrows the
# parked crew for itself (an eager operation); one made when every posting slot
# is taken starts threads as before. A `Pool` made inside the operation sends
# its rounds to the crew as well, so the same threads run every stage and none
# goes cold between them.

comptime _POSTINGS = 64
# A posting's state bit set by `retire`: no helper may join it again, nor
# hand back a slot it took (bit 31 of the running count's word).
comptime _CLOSED = Int64(1) << 31
# Open pipeline schedules (`dataframe.scheduler`) a crew serves at once.
# Slot s is five words at `schedules + 40s`: the schedule's address, the
# function that runs one of its queued tasks (`_Entry`, 1 when it ran one),
# its stamp, a state word (the threads in it now, `_CLOSED` set while the
# slot is free or closing) and the function that tells whether a task is
# queued (`_Entry`, 1 when one is).
comptime _SCHEDULES = 64
# How long a crew thread looks for work before parking. A thread that sleeps
# wakes on a core the CPU governor (schedutil) has clocked down, and runs its
# next jobs slower than a thread started fresh (we measured a group-by's jobs
# 1.5x slower); one kept busy between stages stays at full clock. Gaps inside a
# query are mostly serial stretches of a few milliseconds, so 50 ms covers them;
# the crew is joined when the operation ends, so no thread spins past it. A crew
# larger than the performance cores parks at once instead, as a `Pool` does
# (`_pool_spin_limit`): on an M1 (4P+4E), eight threads spinning held every
# core, so the system's other threads took one of ours for a whole 10 ms time
# slice, and one run in two of a 5M-row filtered sum took 9-13 ms instead of 2.1
# ms.
comptime _CREW_SPIN_NS = 50_000_000


struct _Crew(Movable):
    """Crew state at a fixed heap address: the threads' lock and signal,
    the stop flag, and `_POSTINGS` postings. Posting p is two words at
    `postings + 16p`: the address of a `_Claims` (0 when free), and a state
    word holding the helpers still wanted (high 32 bits) and the crew
    threads running its jobs now (low 32 bits), changed together so a
    caller can stop new joiners and wait for the last one."""

    var mutex: Array[UInt8, _SYNC_BYTES]
    var cond: Array[UInt8, _SYNC_BYTES]
    var stopping: Atomic[Int64]
    var postings: Int
    var _postings: List[Atomic[Int64]]
    var schedules: Int
    var _schedules: List[Atomic[Int64]]
    var _thread_ids: List[UInt64]
    var threads: Int
    # Threads are created by the first `run_jobs` that posts work (0 not
    # yet, 1 being created, 2 created), so an operation with nothing to run
    # in parallel creates none. Their ids sit at `ids`, room for `wanted`.
    var spawned: Atomic[Int64]
    var ids: Int
    var wanted: Int
    # How long a thread looks for work before parking (`_CREW_SPIN_NS`).
    var spin_ns: Int
    # The process-wide helper budget's counter, looked up once: its
    # threads take and return budget slots between every pair of jobs.
    var budget: Int

    def __init__(out self, wanted: Int):
        self.mutex = Array[UInt8, _SYNC_BYTES](fill=0)
        self.cond = Array[UInt8, _SYNC_BYTES](fill=0)
        self.stopping = Atomic[Int64](0)
        self._postings = List[Atomic[Int64]](unsafe_uninit_length=2 * _POSTINGS)
        for slot in range(2 * _POSTINGS):
            self._postings.unsafe_ptr().unsafe_offset(slot).unsafe_write(
                Atomic[Int64](0)
            )
        self._schedules = List[Atomic[Int64]](
            unsafe_uninit_length=5 * _SCHEDULES
        )
        for slot in range(5 * _SCHEDULES):
            self._schedules.unsafe_ptr().unsafe_offset(slot).unsafe_write(
                Atomic[Int64](_CLOSED if slot % 5 == 3 else 0)
            )
        self._thread_ids = List[UInt64](length=max(wanted, 1), fill=0)
        self.postings = Int(self._postings.unsafe_ptr())
        self.schedules = Int(self._schedules.unsafe_ptr())
        self.threads = 0
        self.spawned = Atomic[Int64](0)
        self.ids = Int(self._thread_ids.unsafe_ptr())
        self.wanted = wanted
        # The crew's threads and the operation's own.
        self.spin_ns = 0 if wanted + 1 > _performance_core_count() else (
            _CREW_SPIN_NS
        )
        self.budget = Int(Pointer(to=_helpers()))

    def spawn(mut self, address: Int):
        """Start the threads, once: the caller that wins the flag creates
        one thread, which creates the rest and then works, so the caller
        goes on to its jobs after a single thread creation rather than
        all of them (creating seven took 205 us before any could help).
        Another caller goes on, as its posting is served by whichever
        threads are up and by itself."""
        var none = Int64(0)
        if not self.spawned.compare_exchange(none, Int64(1)):
            return
        if self.wanted <= 0:
            self.spawned.store(2)
            return
        var entry: _Entry = _crew_spawner
        var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
        # Counted before it starts: the first thread counts those it
        # creates, after this write.
        self.threads = 1
        var rc = external_call["pthread_create", Int32](
            self.ids, 0, entry_address, address
        )
        if rc != 0:
            self.threads = 0
            self.spawned.store(2)

    def _mutex(self) -> Int:
        return Int(self.mutex.unsafe_ptr())

    def _cond(self) -> Int:
        return Int(self.cond.unsafe_ptr())

    def _claims(self, p: Int) -> ref[MutAnyOrigin] Atomic[Int64]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.postings + 16 * p
        )[]

    def _state(self, p: Int) -> ref[MutAnyOrigin] Atomic[Int64]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.postings + 16 * p + 8
        )[]

    def _take(mut self) -> Int:
        """Join a posting that still wants a helper: its index; -1 when
        none wants one, -2 when one does but the thread budget is spent.

        A thread takes its budget slot as it joins, not the caller when it
        posts: a call made while every helper is busy still posts, and the
        threads another call gives back join it and claim its remaining
        jobs (a pipeline's morsels come from a shared cursor), so freed
        threads claim waiting work. Post-time-only joining allowed the
        first of two concurrent pipelines to take every helper, forcing the
        other to run on its caller."""
        var starved = False
        for p in range(_POSTINGS):
            var state = self._state(p).load()
            while (state >> 32) > 0:
                # One fewer wanted, one more running, in one step; then the
                # budget slot. Joined first, the thread is counted running,
                # so `retire` waits for it either way: reserving first, a
                # thread could hold a slot for a posting retired before it
                # joined, past the call's return.
                if not self._state(p).compare_exchange(
                    state, state - (Int64(1) << 32) + 1
                ):
                    state = self._state(p).load()
                    continue
                if _reserve_from(self.budget, self.wanted, 1) > 0:
                    return p
                # The budget is spent: leave, handing the slot back to a
                # thread the budget frees later, unless the posting closed.
                while True:
                    var now = self._state(p).load()
                    var back = now - 1
                    if now & _CLOSED == 0:
                        back += Int64(1) << 32
                    if self._state(p).compare_exchange(now, back):
                        break
                starved = True
                break
        return -2 if starved else -1

    def _slot(self, s: Int, word: Int) -> ref[MutAnyOrigin] Atomic[Int64]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.schedules + 40 * s + 8 * word
        )[]

    def open_schedule(
        mut self, schedule: Int, step: Int, queued: Int, stamp: Int
    ) -> Int:
        """Offer a pipeline schedule's queued tasks to every thread of the
        crew: any free crew thread, or one waiting in an older schedule,
        runs them one at a time (`step`, while `queued`) until the schedule
        closes. The slot's index, or -1 when every slot is taken."""
        for s in range(_SCHEDULES):
            var free = Int64(0)
            if self._slot(s, 0).compare_exchange(free, Int64(schedule)):
                self._slot(s, 1).store(Int64(step))
                self._slot(s, 2).store(Int64(stamp))
                self._slot(s, 4).store(Int64(queued))
                self._slot(s, 3).store(0)
                _ = external_call["pthread_mutex_lock", Int32](self._mutex())
                _ = external_call["pthread_cond_broadcast", Int32](self._cond())
                _ = external_call["pthread_mutex_unlock", Int32](self._mutex())
                return s
        return -1

    def close_schedule(mut self, s: Int):
        """Turn new threads away from slot `s`, wait for the ones in it to
        leave, then free it."""
        while True:
            var state = self._slot(s, 3).load()
            if self._slot(s, 3).compare_exchange(state, state | _CLOSED):
                break
        while self._slot(s, 3).load() & ~_CLOSED != 0:
            _ = external_call["sched_yield", Int32]()
        self._slot(s, 0).store(0)

    def step(mut self, own: Int, stamp: Int) -> Bool:
        """Run one queued task of an open schedule other than slot `own`:
        True when one ran. A thread waiting for its own schedule (`stamp`
        its stamp) runs only tasks of schedules stamped after it -- one
        nested in its tasks, or one started beside it -- since an older one
        may be waiting on the task this thread is the caller of. A free
        crew thread (`stamp` -1) runs any, with a budget slot
        (`_reserve_helpers`) as a posting's jobs take. A task never waits
        for its schedule's other tasks, so a thread leaves a schedule as
        soon as it has run one, and goes wherever work is queued next."""
        for s in range(_SCHEDULES):
            if s == own:
                continue
            var state = self._slot(s, 3).load()
            if state & _CLOSED != 0:
                continue
            if not self._slot(s, 3).compare_exchange(state, state + 1):
                continue
            # Joined: the slot stays open until this thread leaves.
            var ran = 0
            var schedule = Int(self._slot(s, 0).load())
            var queued = Int(self._slot(s, 4).load())
            if (stamp < 0 or Int(self._slot(s, 2).load()) > stamp) and Pointer(
                to=queued
            ).unsafe_bitcast[_Entry]()[](schedule) != 0:
                var free = stamp < 0
                if not free or _reserve_helpers(1) > 0:
                    var step = Int(self._slot(s, 1).load())
                    ran = Pointer(to=step).unsafe_bitcast[_Entry]()[](schedule)
                    if free:
                        _release_helpers(1)
            _ = self._slot(s, 3).fetch_sub(1)
            if ran != 0:
                return True
        return False

    def _scheduling(mut self) -> Bool:
        """Whether any schedule is open: its tasks may be queued at any
        moment, so a free thread looks for them rather than parking."""
        for s in range(_SCHEDULES):
            if self._slot(s, 3).load() & _CLOSED == 0:
                return True
        return False

    def _wanted(mut self) -> Bool:
        for p in range(_POSTINGS):
            if (self._state(p).load() >> 32) > 0:
                return True
        return False

    def post(mut self, claims: Int, helpers: Int) -> Int:
        """Offer a job list to `helpers` crew threads; the posting's index,
        or -1 when every posting is taken."""
        for p in range(_POSTINGS):
            var free = Int64(0)
            if self._claims(p).compare_exchange(free, Int64(claims)):
                self._state(p).store(Int64(helpers) << 32)
                _ = external_call["pthread_mutex_lock", Int32](self._mutex())
                _ = external_call["pthread_cond_broadcast", Int32](self._cond())
                _ = external_call["pthread_mutex_unlock", Int32](self._mutex())
                return p
        return -1

    def retire(mut self, p: Int, claims: Int):
        """Wait until the posting's jobs are done and no crew thread is in
        it, then free it. New helpers are turned away first. While it
        waits, the caller runs other postings' jobs (`_help`)."""
        ref list = Pointer[_Claims, MutAnyOrigin](unsafe_from_address=claims)[]
        while True:
            var state = self._state(p).load()
            if self._state(p).compare_exchange(
                state, (state & 0xFFFFFFFF) | _CLOSED
            ):
                break
        while self._state(p).load() & ~_CLOSED != 0 or list.done.load() < Int64(
            list.count
        ):
            if not self._help(p):
                _ = external_call["sched_yield", Int32]()
        self._claims(p).store(0)

    def _help(mut self, own: Int) -> Bool:
        """Join another posting that still wants a helper and run its
        jobs: True when it ran some. A caller whose own jobs are taken
        waits for the threads running them, and the jobs those threads
        start wait for helpers. Run queued work while waiting, so nested
        jobs can progress instead of leaving all workers blocked. The
        caller's thread already runs jobs, so it joins without a budget
        slot (`_reserve_helpers`): the threads running jobs stay at the
        budget plus the callers. A posting it joins was made by a job that
        does not wait on its own caller, so no wait cycle forms."""
        for q in range(_POSTINGS):
            if q == own:
                continue
            var state = self._state(q).load()
            while (state >> 32) > 0:
                if not self._state(q).compare_exchange(
                    state, state - (Int64(1) << 32) + 1
                ):
                    state = self._state(q).load()
                    continue
                # Joined, the posting stays put: read its list again, as
                # the slot may have been reposted since the check above.
                var claims = self._claims(q).load()
                if claims == 0:
                    _ = self._state(q).fetch_sub(1)
                    break
                Pointer[_Claims, MutAnyOrigin](
                    unsafe_from_address=Int(claims)
                )[].run()
                _ = self._state(q).fetch_sub(1)
                return True
        return False


def _crew_spawner(address: Int) abi("C") -> Int:
    """The crew's first thread: creates the others (their ids after its
    own), marks the crew started, then works as any crew thread does."""
    ref crew = Pointer[_Crew, MutAnyOrigin](unsafe_from_address=address)[]
    var entry: _Entry = _crew_worker
    var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
    for t in range(1, crew.wanted):
        if crew.stopping.load() != 0:
            break
        var rc = external_call["pthread_create", Int32](
            crew.ids + 8 * t, 0, entry_address, address
        )
        if rc != 0:
            break
        crew.threads += 1
    crew.spawned.store(2)
    return _crew_worker(address)


def _crew_worker(address: Int) abi("C") -> Int:
    ref crew = Pointer[_Crew, MutAnyOrigin](unsafe_from_address=address)[]
    while True:
        if crew.stopping.load() != 0:
            return 0
        var p = crew._take()
        if p < 0:
            var deadline = perf_counter_ns() + crew.spin_ns
            while p < 0 and crew.stopping.load() == 0:
                for _ in range(64):
                    p = crew._take()
                    if p >= 0:
                        break
                if p >= 0:
                    break
                # A queued task of an open schedule.
                if crew.step(-1, -1):
                    deadline = perf_counter_ns() + crew.spin_ns
                    continue
                if p == -2 or crew._scheduling():
                    # Work is waiting for a thread the budget has not
                    # freed, or a schedule may queue tasks any moment:
                    # yield rather than park, and look again.
                    _ = external_call["sched_yield", Int32]()
                    deadline = perf_counter_ns() + crew.spin_ns
                    continue
                if perf_counter_ns() > deadline:
                    break
        if p < 0:
            _ = external_call["pthread_mutex_lock", Int32](crew._mutex())
            while (
                not crew._wanted()
                and not crew._scheduling()
                and crew.stopping.load() == 0
            ):
                _ = external_call["pthread_cond_wait", Int32](
                    crew._cond(), crew._mutex()
                )
            _ = external_call["pthread_mutex_unlock", Int32](crew._mutex())
            continue
        Pointer[_Claims, MutAnyOrigin](
            unsafe_from_address=Int(crew._claims(p).load())
        )[].run()
        # Out of work: give the thread back to the budget now, as
        # `_claim_worker` does, so a job still running can start helpers.
        _ = Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=crew.budget
        )[].fetch_sub(1)
        _ = crew._state(p).fetch_sub(1)


def _crew_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
    pointer.unsafe_write(Atomic[Int64](0))
    return pointer.unsafe_bitcast[NoneType]()


def _crew_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    pass


def _current_crew() -> ref[MutAnyOrigin] Atomic[Int64]:
    """The address of the running crew's state, or 0."""
    var address = _get_global["DATAFRAME_CREW", _crew_init, _crew_keep]()
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )[]


def _parked_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
    pointer.unsafe_write(Atomic[Int64](0))
    return pointer.unsafe_bitcast[NoneType]()


def _parked_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    pass


def _parked_crew() -> ref[MutAnyOrigin] Atomic[Int64]:
    """The address of the crew kept between operations, or 0: its threads
    are parked, waiting for the next operation's work."""
    var address = _get_global[
        "DATAFRAME_PARKED_CREW", _parked_init, _parked_keep
    ]()
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )[]


def _stop_crew(address: Int):
    """Stop and join a crew's threads, and free its state."""
    ref state = Pointer[_Crew, MutAnyOrigin](unsafe_from_address=address)[]
    _ = external_call["pthread_mutex_lock", Int32](state._mutex())
    state.stopping.store(1)
    _ = external_call["pthread_cond_broadcast", Int32](state._cond())
    _ = external_call["pthread_mutex_unlock", Int32](state._mutex())
    # The first thread may still be creating the others.
    while state.spawned.load() == 1:
        _ = external_call["sched_yield", Int32]()
    var ids = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=state.ids)
    for t in range(state.threads):
        _ = external_call["pthread_join", Int32](ids[unsafe_offset=t], 0)
    _ = external_call["pthread_mutex_destroy", Int32](state._mutex())
    _ = external_call["pthread_cond_destroy", Int32](state._cond())
    var owner = OwnedPointer(
        unsafe_from_raw_pointer=Pointer[_Crew, MutUntrackedOrigin](
            unsafe_from_address=address
        )
    )
    _ = owner^


struct Crew(Movable):
    """Helper threads for the `run_jobs` calls of one operation. `start`
    begins one unless one is already running (then this one does nothing),
    and `release` must be called when the operation ends, error or not.

    The threads outlive the operation: `release` parks a crew whose threads were
    created, and the next `start` takes it back, so a query pays thread
    creation once, not each time (seven threads took 266 us). A crew is
    kept only while `DATAFRAME_THREADS` (or the core count) is what it was
    sized for; a start under another setting joins the parked threads and
    creates a crew of the new size."""

    var address: Int

    def __init__(out self):
        self.address = 0

    @staticmethod
    def start() -> Crew:
        var crew = Crew()
        var helpers = configured_workers() - 1
        if helpers <= 0 or _current_crew().load() != 0:
            return crew^
        var address = 0
        # A parked crew of the right size is taken back.
        var parked = _parked_crew().load()
        if parked != 0 and _parked_crew().compare_exchange(parked, Int64(0)):
            ref old = Pointer[_Crew, MutAnyOrigin](
                unsafe_from_address=Int(parked)
            )[]
            if old.wanted == helpers:
                address = Int(parked)
            else:
                _stop_crew(Int(parked))
        if address == 0:
            var owner = OwnedPointer(_Crew(helpers))
            var pointer = owner^.unsafe_take_allocation().unsafe_leak()
            address = Int(pointer)
            ref state = pointer[]
            _ = external_call["pthread_mutex_init", Int32](state._mutex(), 0)
            _ = external_call["pthread_cond_init", Int32](state._cond(), 0)
        # No thread yet for a new crew: the first `run_jobs` with work for
        # helpers creates them (`_Crew.spawn`). A query that runs nothing in
        # parallel pays no thread creation (a 21-row filter took 290 us, 266
        # of them starting and joining seven threads).
        crew.address = address
        var none = Int64(0)
        if not _current_crew().compare_exchange(none, Int64(address)):
            # Another operation started one first: stop ours.
            crew.release()
        return crew^

    @staticmethod
    def shutdown():
        """Join the parked crew's threads and free it, if there is one: the
        next operation creates its threads again."""
        var parked = _parked_crew().load()
        if parked != 0 and _parked_crew().compare_exchange(parked, Int64(0)):
            _stop_crew(Int(parked))

    def release(mut self):
        """End the operation: park the crew for the next one when its
        threads were created and none is parked already, else stop and join
        them. Idempotent."""
        if self.address == 0:
            return
        ref state = Pointer[_Crew, MutAnyOrigin](
            unsafe_from_address=self.address
        )[]
        var mine = Int64(self.address)
        _ = _current_crew().compare_exchange(mine, Int64(0))
        # Threads still being created are waited for and parked with the
        # rest: stopping them instead would make the next operation create
        # them all again, so an operation shorter than the creation of the
        # crew (a small eager call) would pay it every time.
        while state.spawned.load() == 1:
            _ = external_call["sched_yield", Int32]()
        if state.spawned.load() == 2 and state.threads > 0:
            var none = Int64(0)
            if _parked_crew().compare_exchange(none, Int64(self.address)):
                self.address = 0
                return
        _stop_crew(self.address)
        self.address = 0


def _run_on_crew[
    J: Job
](mut slots: List[_Slot[J]], entry: Int, threads: Int,) -> Bool:
    """Run every slot with crew threads and the caller; False (nothing
    run) when no crew is running or every posting is taken. Crew threads
    join while jobs remain, each as the budget frees a thread for it;
    a waiting caller (`_Crew._help`) joins too."""
    var address = Int(_current_crew().load())
    if address == 0:
        return False
    var helpers = min(len(slots), threads) - 1
    if helpers <= 0:
        return False
    ref crew = Pointer[_Crew, MutAnyOrigin](unsafe_from_address=address)[]
    if crew.spawned.load() != 2:
        crew.spawn(address)
    var claims = _Claims(
        Int(slots.unsafe_ptr()), size_of[_Slot[J]](), len(slots), entry
    )
    var claims_address = Int(Pointer(to=claims))
    var p = crew.post(claims_address, helpers)
    if p < 0:
        return False
    claims.run()
    crew.retire(p, claims_address)
    _ = claims^
    return True


trait Rounds:
    """Work done as rounds of tasks: the tasks of a round may all run at
    the same time, each on its own thread, and a round starts only once
    the one before has ended. A pipeline's finish runs them as tasks of
    its schedule; work no schedule runs uses `run_rounds`."""

    def next_round(mut self) raises -> Int:
        """The serial step before each round, called first and again
        after the last task of each round: how many tasks the next round
        splits into (at most `configured_workers()`), 0 when the work is
        done."""
        ...

    def round_task(mut self, task: Int) raises:
        """Task `task` of the current round."""
        ...


struct _RoundTask[R: Rounds](Job):
    """One task of a round of the `Rounds` at `rounds`."""

    var rounds: Int
    var task: Int

    def __init__(out self, rounds: Int, task: Int):
        self.rounds = rounds
        self.task = task

    def run(mut self) raises:
        Pointer[Self.R, MutAnyOrigin](
            unsafe_from_address=self.rounds
        )[].round_task(self.task)


def run_rounds[R: Rounds](mut rounds: R) raises:
    """Every round of `rounds`, one after another, for work no schedule
    runs: a round of one task runs here, a larger one as jobs."""
    while True:
        var tasks = rounds.next_round()
        if tasks == 0:
            return
        if tasks == 1:
            rounds.round_task(0)
            continue
        var jobs = List[_RoundTask[R]](capacity=tasks)
        for t in range(tasks):
            jobs.append(_RoundTask[R](Int(Pointer(to=rounds)), t))
        run_jobs(jobs)


def run_rounds_serially[R: Rounds](mut rounds: R) raises:
    """Every round of `rounds` on this thread, each round's tasks one
    after another: for work that is already one task's share of a
    parallel step, whose other tasks keep the other threads busy."""
    while True:
        var tasks = rounds.next_round()
        if tasks == 0:
            return
        for t in range(tasks):
            rounds.round_task(t)


def round_width(jobs: Int) -> Int:
    """The tasks a round of `jobs` pieces of work splits into: one per
    piece, at most one per worker (task t then takes pieces t, t + width,
    ...)."""
    return min(jobs, max(1, configured_workers()))


def _running_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
    pointer.unsafe_write(Atomic[Int64](0))
    return pointer.unsafe_bitcast[NoneType]()


def _running_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    pass


def _running_schedules() -> ref[MutAnyOrigin] Atomic[Int64]:
    """How many schedules are running in the process."""
    var address = _get_global[
        "DATAFRAME_RUNNING_SCHEDULES", _running_init, _running_keep
    ]()
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )[]


def _task_key_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[UInt32](length=1)).unsafe_leak()
    pointer.unsafe_write(UInt32(0))
    _ = external_call["pthread_key_create", Int32](Int(pointer), 0)
    return pointer.unsafe_bitcast[NoneType]()


def _task_key() -> UInt32:
    """The thread-specific key that marks a thread running a shared task."""
    var address = _get_global[
        "DATAFRAME_SHARED_TASK_KEY", _task_key_init, _running_keep
    ]()
    return Pointer[UInt32, MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )[]


def in_shared_task() -> Bool:
    """Whether this thread runs one of several tasks of a schedule's event
    (`set_shared_task`)."""
    return external_call["pthread_getspecific", Int](_task_key()) != 0


def set_shared_task(shared: Bool):
    """Mark this thread as running one of several tasks of a schedule's
    event, or not. The other tasks of that event keep the other threads
    busy, so the task's own share of the work runs on its thread: jobs it
    starts run here, one after another, rather than as work no schedule
    sees."""
    _ = external_call["pthread_setspecific", Int32](
        _task_key(), 1 if shared else 0
    )


def _trace_nested[J: Job]():
    """Trace jobs started inside a schedule's task: work no schedule
    sees."""
    if _running_schedules().load() > 0:
        trace_path("parallel.jobs_in_task")
        if getenv("DATAFRAME_TRACE_NESTED_JOBS"):
            print(
                "dataframe-path: jobs.", reflect[J].name(), file=stderr, sep=""
            )


def run_jobs[J: Job](mut jobs: List[J]) raises:
    """Run every job and return them, in order, with their results.

    Threads come from the process-wide budget (`_reserve_helpers`), so at
    most `configured_workers()` threads run jobs at once, across nested and
    concurrent calls (#390). When the budget covers a thread per job, the
    caller runs the last one. Otherwise the threads it does cover, and the
    caller, claim jobs one at a time until none are left: a caller may cut
    work finer than the thread count for balance, and a job that starts
    jobs while every helper is busy runs them on its own thread.

    The memory limit is checked before and after the jobs run
    (`check_memory`): a round of jobs is where a kernel's large outputs are
    allocated, and the check raises the `out of memory` error on the
    calling thread.
    """
    check_memory()
    _run_jobs(jobs, Int.max)
    check_memory()


def _run_jobs[J: Job](mut jobs: List[J], limit: Int) raises:
    """`run_jobs` on at most `limit` threads, the caller included."""
    if len(jobs) == 0:
        return
    if len(jobs) > 1 and in_shared_task():
        # One task's share of a schedule's event: the jobs run here.
        for j in range(len(jobs)):
            jobs[j].run()
        return
    if len(jobs) > 1:
        _trace_nested[J]()
    if len(jobs) > 1 and limit > 1 and _current_crew().load() == 0:
        # An eager call outside any operation borrows the parked crew for
        # this call, by reusing the process-wide worker
        # pool: starting and joining seven threads each call cost an 18-row
        # by 600K-row join 0.85 ms against 0.23 ms on a crew (#378).
        var crew = Crew.start()
        if crew.address != 0:
            try:
                _run_jobs(jobs, limit)
            except e:
                crew.release()
                raise e^
            crew.release()
            return
    var slots = List[_Slot[J]](capacity=len(jobs))
    while len(jobs) > 0:
        slots.append(_Slot[J](jobs.pop(0)))
    var entry: _Entry = _entry[J]
    var entry_address = Pointer(to=entry).unsafe_bitcast[Int]()[]
    if len(slots) > 1 and _run_on_crew(slots, entry_address, limit):
        for t in range(len(slots)):
            if slots[t].failed:
                raise Error(slots[t].message)
        while len(slots) > 0:
            jobs.append(slots.pop(0).into_job())
        return
    var helper: _Entry = _helper_entry[J]
    var helper_address = Pointer(to=helper).unsafe_bitcast[Int]()[]
    var spawned = _reserve_helpers(min(len(slots), limit) - 1)
    # With a thread per job, the caller runs the last one; with fewer, the
    # threads and the caller claim jobs until none are left.
    var claiming = spawned < len(slots) - 1
    var claims = _Claims(
        Int(slots.unsafe_ptr()), size_of[_Slot[J]](), len(slots), entry_address
    )
    var threads = List[UInt64](length=spawned, fill=0)
    var started = 0
    var spawn_error = String()
    var claim_entry: _Entry = _claim_worker
    var claim_address = Pointer(to=claim_entry).unsafe_bitcast[Int]()[]
    for t in range(spawned):
        var rc: Int32
        if claiming:
            rc = external_call["pthread_create", Int32](
                Int(threads.unsafe_ptr()) + 8 * t,
                0,
                claim_address,
                Int(Pointer(to=claims)),
            )
        else:
            rc = external_call["pthread_create", Int32](
                Int(threads.unsafe_ptr()) + 8 * t,
                0,
                helper_address,
                Int(Pointer(to=slots[t])),
            )
        if rc != 0:
            spawn_error = "pthread_create failed with code " + String(rc)
            break
        started += 1
    if claiming:
        # The caller claims too; if a thread failed to start, it and the
        # threads that did start still finish every job.
        claims.run()
    else:
        # The caller does the last job itself (or every unstarted job on
        # error).
        for t in range(started, len(slots)):
            slots[t].run()
    for t in range(started):
        _ = external_call["pthread_join", Int32](threads[t], 0)
    # Started threads returned their own; these never started.
    _release_helpers(spawned - started)
    _ = claims^
    if spawn_error:
        raise Error(spawn_error)
    for t in range(len(slots)):
        if slots[t].failed:
            raise Error(slots[t].message)
    while len(slots) > 0:
        jobs.append(slots.pop(0).into_job())


# Target rows per morsel of an
# in-memory source aims for.
comptime IDEAL_MORSEL_ROWS = 100_000


def morsel_size(
    height: Int,
    workers: Int,
    align: Int = 64,
    least: Int = STANDARD_VECTOR_SIZE,
) -> Int:
    """Rows in each morsel of an in-memory source of `height` rows, as
    Choose the ideal morsel count, rounded
    up to a multiple of the workers so the last round of morsels is as full
    as the first, then the rows divided among them. The workers claim the
    morsels from a shared cursor, so uneven work still balances. At least
    `least` rows: a vector by default, the unit a pipeline runs over, so an input of one vector
    is one morsel and one task (`task_count` sizes a kernel's tasks the same
    way). Rounded up to a multiple of `align`: 64 rows by default, so a
    morsel's validity bitmaps start on a byte."""
    var lanes = max(1, workers)
    var ideal = max(1, height // IDEAL_MORSEL_ROWS)
    var count = ideal + (lanes - ideal % lanes) % lanes
    var size = max(least, (height + count - 1) // count)
    return (size + align - 1) // align * align


def morsel_ranges(ends: List[Int], workers: Int, align: Int = 64) -> List[Int]:
    """(offset, length) pairs covering the rows of chunks ending at `ends`,
    in `morsel_size` pieces of the whole height. A morsel never crosses a
    chunk boundary, so its columns stay one contiguous buffer each."""
    var height = ends[len(ends) - 1] if len(ends) > 0 else 0
    var size = morsel_size(height, workers, align)
    var ranges = List[Int]()
    var start = 0
    for end in ends:
        var at = start
        while at < end:
            var length = min(size, end - at)
            ranges.append(at)
            ranges.append(length)
            at += length
        start = end
    return ranges^


def source_tasks(morsels: Int, workers: Int) -> Int:
    """Tasks for a pipeline on `workers` threads whose source holds
    `morsels` morsels (-1 when they are not known ahead, as a file's
    batches are not): one a thread, up to the source's parallelism. Each
    task takes morsels from the source until none is left, so a thread
    that finishes a morsel early takes the next one and the work balances
    itself; a task beyond the morsel count would only find the source
    empty. A source of one morsel runs as one task."""
    if morsels < 0:
        return max(1, workers)
    return max(1, min(workers, morsels))


def configured_workers() -> Int:
    """The thread count itself: `DATAFRAME_THREADS` if set, else the
    physical core count."""
    var configured = num_physical_cores()
    var setting = getenv("DATAFRAME_THREADS")
    if setting:
        try:
            configured = Int(setting)
        except:
            pass
    return max(1, configured)


def worker_count(rows: Int) -> Int:
    """Tasks for a kernel over `rows` rows (see the module docstring)."""
    return task_count(rows, configured_workers())


def task_count(rows: Int, workers: Int) -> Int:
    """Tasks for `rows` rows on `workers` threads: one a thread, each at
    least one whole vector of `STANDARD_VECTOR_SIZE` rows. The vector is
    the unit a kernel's inner loops run over, so a task's fixed cost (a
    crew thread taking it, its output buffers) is paid at most once per
    vector, and an input a thread could finish in one vector stays on
    the calling thread. Work per row does not change the count: a task
    over more rows takes longer, but the threads are just as busy."""
    return max(1, min(workers, rows // STANDARD_VECTOR_SIZE))


def partitions(rows: Int, workers: Int, align: Int) -> List[Int]:
    """Boundaries of `workers` contiguous ranges covering [0, rows), each a
    multiple of `align` rows except the last. Returns workers + 1 offsets."""
    var bounds = List[Int](capacity=workers + 1)
    var step = (rows + workers - 1) // max(workers, 1)
    step = ((step + align - 1) // align) * align
    for w in range(workers):
        bounds.append(min(rows, w * step))
    bounds.append(rows)
    return bounds^
