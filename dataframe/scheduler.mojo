"""Pipelines scheduled by events.

A query's independent pipelines -- the build sides of a stream's joins and the
probe that depends on them, the inputs of an eager join, shared subplans -- are
scheduled by their data dependencies. Each pipeline becomes five events:
initialize, execute, prepare finish, finish and complete, each depending on the
one before. A pipeline that depends on another (its source is the other's sink)
executes only after the other completes, and sibling join builds under one
parent all execute before any prepares its finish, and all prepare before any
finishes. An event whose dependencies are done schedules its tasks on one queue;
an event with no tasks finishes at once, and finishing completes a dependency of
each parent. The query is done when every pipeline's complete event has
finished.

The caller takes tasks from that queue until then, and so does every
crew thread with nothing of its own to do: the schedule is open to the
crew while it runs (`_Crew.open_schedule`), and a free thread runs one
queued task at a time of whichever open schedule has one, bound to
none, so threads go where work is queued and no schedule keeps idle
threads from another. A pipeline never waits for another it does not
depend on, and independent builds run at the same time. A pipeline says
how many tasks its execute event makes only when that event schedules,
since only then are its inputs known: a stream's probe makes one a
thread, up to its source's morsels, and each takes morsels until none
is left. A thread waiting for its own schedule runs the tasks of
schedules started after it (nested in its tasks, or beside it) and the
jobs running tasks post to the crew (`_Crew._help`): a build side's own
plan still runs inside its one execute task. A finish event whose sink's
finalize has parallel work
(filling a join build's pointer table) adds that work's tasks to the
queue, and finishes
after the last of them, so the work spreads over every thread while
nothing reads the sink early. The serial step after those tasks may add
another round of them, as a merge that halves its runs each round does,
so a finish of any number of parallel rounds never waits on a nested
run.
"""
from std.atomic import Atomic
from std.ffi import _get_global, external_call
from std.memory import ArcPointer, Layout, Pointer, alloc
from std.time import perf_counter_ns

from dataframe.parallel import (
    Crew,
    _Crew,
    _Entry,
    _current_crew,
    _running_schedules,
    configured_workers,
    in_shared_task,
    set_shared_task,
)
from dataframe.storage.allocation import check_memory
from dataframe.trace import trace_path

# The five events of a pipeline, in the order each depends on the last.
comptime STAGE_INITIALIZE = 0
comptime STAGE_EXECUTE = 1
comptime STAGE_PREPARE_FINISH = 2
comptime STAGE_FINISH = 3
comptime STAGE_COMPLETE = 4

# A join's build side is a JOIN_BUILD child of the pipeline that probes it;
# sibling builds share the prepare-finish barrier.
comptime META_REGULAR = 0
comptime META_JOIN_BUILD = 1

# A queued task: its event in the high 32 bits, its index in the low.
comptime _TASK_BITS = 32


def _queue_capacity(outstanding: Int) -> Int:
    """The ring's slot count: a power of two of at least `outstanding`."""
    var capacity = 1
    while capacity < outstanding:
        capacity <<= 1
    return capacity


trait SchedulablePipeline(Deinitable, Movable):
    """A pipeline's work, as its events' tasks run it."""

    def initialize(mut self) raises:
        """Reset the sink before any execute task runs."""
        ...

    def max_execute_tasks(self) -> Int:
        """The most execute tasks `execute_tasks` can make, known before
        any event runs: the queue is sized from it."""
        ...

    def execute_tasks(mut self) raises -> Int:
        """Called when the execute event is scheduled (its dependencies
        complete, so its inputs exist): set up the source and operators, and say
        how many tasks to make (at least one, at most `max_execute_tasks`)."""
        ...

    def execute(mut self, task: Int) raises:
        """One execute task: run the pipeline's source into its sink."""
        ...

    def prepare_finalize(mut self) raises:
        """Prepare the sink's finish once every execute task is done, before any
        sibling build finishes."""
        ...

    def finalize(mut self) raises:
        """Finish the sink: its result is ready for the pipelines that depend on
        it."""
        ...

    def max_finalize_tasks(self) -> Int:
        """The most tasks one call of `finalize_tasks` can make, known
        before any event runs: the queue is sized from it."""
        return 0

    def finalize_tasks(mut self) raises -> Int:
        """After `finalize`, and again after each `finish_finalize`: how
        many tasks the sink's next round of finalize work splits into, all
        of which must run before the finish event's parents may start (a
        join build filling its pointer table); 0 when no work is left."""
        return 0

    def finalize_task(mut self, task: Int) raises:
        """Task `task` of the current round; they run at the same time."""
        pass

    def finish_finalize(mut self) raises:
        """The serial step after the last task of a round."""
        pass


struct MetaPipeline(Copyable, Movable):
    """Pipeline scheduling metadata. parent identifies the consumer of this
    pipeline's sink, and dependencies must complete before execution.
    JOIN_BUILD children with the same parent are siblings. finish_group
    identifies a pipeline whose execution must finish first, such as the
    probe before an unmatched-build scan; -1 means none. Prepare-finish
    waits until all group members finish execution."""

    var type: Int
    var parent: Int
    var dependencies: List[Int]
    var finish_group: Int

    def __init__(
        out self,
        type: Int,
        parent: Int = -1,
        dependencies: List[Int] = List[Int](),
        finish_group: Int = -1,
    ):
        self.type = type
        self.parent = parent
        self.dependencies = dependencies.copy()
        self.finish_group = finish_group


struct PipelineScheduleStage(Copyable, Movable):
    """One event to create: its stage, its pipeline, and the stages it
    waits for."""

    var type: Int
    var pipeline: Int
    var dependencies: List[Int]

    def __init__(out self, type: Int, pipeline: Int):
        self.type = type
        self.pipeline = pipeline
        self.dependencies = List[Int]()


def _add_stage(
    mut stages: List[PipelineScheduleStage], type: Int, pipeline: Int
) -> Int:
    stages.append(PipelineScheduleStage(type, pipeline))
    return len(stages) - 1


def build_pipeline_schedule(
    metas: List[MetaPipeline],
) raises -> List[PipelineScheduleStage]:
    """The events of every pipeline and their dependencies, for MetaPipelines of
    one pipeline each: stage `5p + s` is pipeline p's stage s. Raises on a
    cycle."""
    var stages = List[PipelineScheduleStage](capacity=5 * len(metas))
    for p in range(len(metas)):
        # Each pipeline's own chain: initialize -> execute -> prepare finish ->
        # finish -> complete.
        var initialize = _add_stage(stages, STAGE_INITIALIZE, p)
        var execute = _add_stage(stages, STAGE_EXECUTE, p)
        var prepare_finish = _add_stage(stages, STAGE_PREPARE_FINISH, p)
        var finish = _add_stage(stages, STAGE_FINISH, p)
        var complete = _add_stage(stages, STAGE_COMPLETE, p)
        stages[execute].dependencies.append(initialize)
        stages[prepare_finish].dependencies.append(execute)
        stages[finish].dependencies.append(prepare_finish)
        stages[complete].dependencies.append(finish)
    for p in range(len(metas)):
        # A pipeline dependency is complete only after its sink has
        # finalized.
        for d in metas[p].dependencies:
            if d < 0 or d >= len(metas) or d == p:
                raise Error("pipeline dependency out of range")
            stages[5 * p + STAGE_EXECUTE].dependencies.append(
                5 * d + STAGE_COMPLETE
            )
    # A finish group: each member executes after the one it names, and the
    # group's base prepares its finish after every member executed.
    for p in range(len(metas)):
        var g = metas[p].finish_group
        if g < 0:
            continue
        if g >= len(metas) or g == p:
            raise Error("pipeline finish group out of range")
        stages[5 * p + STAGE_EXECUTE].dependencies.append(5 * g + STAGE_EXECUTE)
        var base = g
        while metas[base].finish_group >= 0:
            base = metas[base].finish_group
        stages[5 * base + STAGE_PREPARE_FINISH].dependencies.append(
            5 * p + STAGE_EXECUTE
        )
    # Sibling join builds: all execute before any runs `prepare_finalize`, and
    # all prepare before any runs `finalize`, so the memory every build needs is
    # known when they finalize.
    for a in range(len(metas)):
        if metas[a].type != META_JOIN_BUILD:
            continue
        for b in range(len(metas)):
            if (
                b == a
                or metas[b].type != META_JOIN_BUILD
                or metas[b].parent != metas[a].parent
            ):
                continue
            stages[5 * a + STAGE_PREPARE_FINISH].dependencies.append(
                5 * b + STAGE_EXECUTE
            )
            stages[5 * a + STAGE_FINISH].dependencies.append(
                5 * b + STAGE_PREPARE_FINISH
            )
    if _has_cycle(stages):
        raise Error("Cyclic dependency in pipeline schedule")
    return stages^


def _has_cycle(stages: List[PipelineScheduleStage]) -> Bool:
    """Whether the dependencies form a cycle, which would leave events waiting
    forever: a depth-first search over the dependencies (0 unvisited, 1 on the
    path, 2 done)."""
    var states = List[Int](length=len(stages), fill=0)
    for start in range(len(stages)):
        if states[start] != 0:
            continue
        var path = List[Int]()
        var next = List[Int]()
        path.append(start)
        next.append(0)
        states[start] = 1
        while len(path) > 0:
            var at = path[len(path) - 1]
            var k = next[len(next) - 1]
            if k == len(stages[at].dependencies):
                states[at] = 2
                _ = path.pop()
                _ = next.pop()
                continue
            next[len(next) - 1] = k + 1
            var dependency = stages[at].dependencies[k]
            if states[dependency] == 1:
                return True
            if states[dependency] == 0:
                states[dependency] = 1
                path.append(dependency)
                next.append(0)
    return False


def _counter(base: Int, i: Int) -> ref[MutAnyOrigin] Atomic[Int64]:
    return Pointer[Atomic[Int64], MutAnyOrigin](
        unsafe_from_address=base + 8 * i
    )[]


struct _Turns(Movable):
    """Whose turn it is when events run one at a time: the event whose
    tasks may run (-1 for none), the events ready after it in the order
    they became ready, and the spin lock over both.

    Every worker of the schedule changes them, so they live in a heap cell
    reached by address, never as part of a `mut self` argument: such an
    argument promises the callee sole access to the value's memory, which
    lets the compiler move its reads and writes across the lock's atomics.
    The changes run under the lock in functions that are not inlined, so
    they are complete before it is released."""

    var gate: Atomic[Int64]
    var turn: Int
    var waiting: List[Int]

    def __init__(out self):
        self.gate = Atomic[Int64](0)
        self.turn = -1
        self.waiting = List[Int]()

    @no_inline
    def _take_or_wait(mut self, event: Int) -> Bool:
        """`event` takes the turn when no event holds it (True), else
        waits for it behind the events ready before it."""
        if self.turn >= 0:
            self.waiting.append(event)
            return False
        self.turn = event
        return True

    @no_inline
    def _pass_on(mut self) -> Int:
        """The turn to the event ready longest: that event, or -1 when
        none is waiting."""
        if len(self.waiting) == 0:
            self.turn = -1
            return -1
        var next = self.waiting.pop(0)
        self.turn = next
        return next


struct _Executor[P: SchedulablePipeline](Movable):
    """The events of one schedule and the queue of their tasks. Lives on
    the caller's stack while the crew works on it; crew threads reach it
    by address."""

    # The caller's List[P], which stays put while the events run.
    var pipelines: Int
    var stage: List[Int]
    var pipeline: List[Int]
    var parents: List[List[Int]]
    var total_dependencies: List[Int]
    var total_tasks: List[Int]
    # A finish event's current round of finalize tasks.
    var round_tasks: List[Int]
    # Each pipeline's `max_execute_tasks`, asked once when the queue is
    # sized.
    var max_execute: List[Int]
    # Atomics, one per event: dependencies finished, tasks finished.
    var finished_dependencies: List[Int64]
    var finished_tasks: List[Int64]
    # The task queue: a ring of slots, each a task record and a sequence
    # number (atomics). Slot `p & mask` holds the task at position p once
    # its sequence is p + 1, and is free for position p + capacity once
    # its sequence is p + capacity. `tail` is the next position to fill,
    # `head` the next to take. A pipeline's events run one after another,
    # and so do its finalize rounds, so at most the largest of its
    # events' task counts is queued for it at once: the ring holds the
    # sum of those over the pipelines, however many rounds there are.
    var records: List[Int64]
    var sequences: List[Int64]
    var mask: Int
    var tail: Atomic[Int64]
    var head: Atomic[Int64]
    var total_pipelines: Int
    var completed_pipelines: Atomic[Int64]
    var failed: Atomic[Int64]
    var error: String
    # When the schedule began: orders it against schedules nested in its
    # tasks (`_Crew.step`).
    var stamp: Int
    # Events one at a time (`run_pipelines`' `one_event`), and whose turn
    # it is (`_Turns`).
    var one_event: Bool
    var turns: ArcPointer[_Turns]
    # The crew serving this schedule (0: none). The schedule is offered to
    # its threads once two tasks that process rows are queued at once
    # (`_share`): one at a time is the caller's, and wakes and creates none.
    var crew: Int
    var shared: Bool
    # The tasks queued that process rows, until the schedule is shared
    # (until then the caller alone queues and takes them).
    var waiting: Int
    # The schedule's place among the crew's open schedules, -1 for none.
    var slot: Int

    def __init__(
        out self,
        mut pipelines: List[Self.P],
        stages: List[PipelineScheduleStage],
    ):
        self.pipelines = Int(Pointer(to=pipelines))
        self.stage = List[Int](capacity=len(stages))
        self.pipeline = List[Int](capacity=len(stages))
        self.parents = List[List[Int]](capacity=len(stages))
        self.total_dependencies = List[Int](capacity=len(stages))
        self.total_tasks = List[Int](capacity=len(stages))
        self.max_execute = List[Int](capacity=len(pipelines))
        self.round_tasks = List[Int](length=len(stages), fill=0)
        for p in range(len(pipelines)):
            self.max_execute.append(max(1, pipelines[p].max_execute_tasks()))
        for s in stages:
            self.stage.append(s.type)
            self.pipeline.append(s.pipeline)
            self.parents.append(List[Int]())
            self.total_dependencies.append(len(s.dependencies))
            # The execute event learns its count when it schedules, a
            # finish event its finalize rounds' as they come. Initialize,
            # prepare finish and finish each make one task; complete makes
            # none and finishes when scheduled.
            var tasks = 0 if s.type == STAGE_COMPLETE else 1
            self.total_tasks.append(tasks)
        var outstanding = 0
        for p in range(len(pipelines)):
            outstanding += max(
                self.max_execute[p],
                pipelines[p].max_finalize_tasks(),
            )
        var capacity = _queue_capacity(outstanding)
        # Each dependency learns its parent, to notify it on finishing.
        for e in range(len(stages)):
            for d in stages[e].dependencies:
                self.parents[d].append(e)
        self.finished_dependencies = List[Int64](length=len(stages), fill=0)
        self.finished_tasks = List[Int64](length=len(stages), fill=0)
        self.records = List[Int64](length=capacity, fill=0)
        self.sequences = List[Int64](capacity=capacity)
        for i in range(capacity):
            self.sequences.append(Int64(i))
        self.mask = capacity - 1
        self.tail = Atomic[Int64](0)
        self.head = Atomic[Int64](0)
        self.total_pipelines = len(pipelines)
        self.completed_pipelines = Atomic[Int64](0)
        self.failed = Atomic[Int64](0)
        self.error = String()
        self.stamp = Int(perf_counter_ns())
        self.one_event = False
        self.turns = ArcPointer(_Turns())
        self.crew = 0
        self.shared = False
        self.waiting = 0
        self.slot = -1

    def _pipelines(self) -> ref[MutAnyOrigin] List[Self.P]:
        return Pointer[List[Self.P], MutAnyOrigin](
            unsafe_from_address=self.pipelines
        )[]

    def schedule_events(mut self):
        """Schedule the events without dependencies; the rest follow as their
        dependencies finish."""
        for e in range(len(self.stage)):
            if self.total_dependencies[e] == 0:
                self._schedule(e)

    def finished(self) -> Bool:
        """Whether every pipeline has completed, or one has failed."""
        return (
            self.completed_pipelines.load() >= Int64(self.total_pipelines)
            or self.failed.load() != 0
        )

    def _turns(self) -> ref[MutAnyOrigin] _Turns:
        return Pointer[_Turns, MutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.turns[]))
        )[]

    def _lock(self):
        ref gate = self._turns().gate
        while True:
            var free = Int64(0)
            if gate.compare_exchange(free, Int64(1)):
                return
            _ = external_call["sched_yield", Int32]()

    def _unlock(self):
        self._turns().gate.store(0)

    def _schedule(mut self, event: Int):
        """Queue the event's tasks once its turn comes (at once unless
        events run one at a time)."""
        if self.one_event:
            self._lock()
            var now = self._turns()._take_or_wait(event)
            self._unlock()
            if not now:
                return
        self._queue_event(event)

    def _next_turn(mut self):
        """The event holding the turn finished: the one ready longest
        takes it."""
        self._lock()
        var next = self._turns()._pass_on()
        self._unlock()
        if next >= 0:
            self._queue_event(next)

    def _queue_event(mut self, event: Int):
        """Queue the event's tasks; an event without tasks finishes now, since
        nothing would ever finish it otherwise."""
        var tasks = self.total_tasks[event]
        if self.stage[event] == STAGE_EXECUTE:
            ref pipeline = self._pipelines()[self.pipeline[event]]
            try:
                tasks = max(1, pipeline.execute_tasks())
                if tasks > self.max_execute[self.pipeline[event]]:
                    raise Error("more execute tasks than max_execute_tasks")
            except e:
                self._fail(e)
                return
            self.total_tasks[event] = tasks
        if tasks == 0:
            self._finish(event)
            return
        for t in range(tasks):
            if not self._push((event << _TASK_BITS) | t):
                return

    def _push(mut self, record: Int) -> Bool:
        """Queue a task record; fails the schedule when the ring has no
        free slot, which its sizing rules out. A slot whose task has been
        taken but not yet released is waited for, not counted as full."""
        var sequences = Int(self.sequences.unsafe_ptr())
        while True:
            var position = self.tail.load()
            var slot = Int(position) & self.mask
            var free = _counter(sequences, slot).load() - position
            if free == 0:
                if self.tail.compare_exchange(position, position + 1):
                    _counter(Int(self.records.unsafe_ptr()), slot).store(
                        Int64(record)
                    )
                    _counter(sequences, slot).store(position + 1)
                    if not self.shared and self._processes_rows(record):
                        self.waiting += 1
                        if self.waiting > 1 and self.crew != 0:
                            self._share()
                    return True
            elif free < 0:
                # The slot still holds the task one lap behind. A taker
                # advances `head` before it marks the slot free, so the
                # ring is full only when `capacity` positions are queued
                # and not yet taken; otherwise that taker is about to
                # release the slot, and the push tries again.
                if position - self.head.load() < Int64(self.mask + 1):
                    continue
                self._fail(Error("pipeline task queue overflow"))
                return False

    def _processes_rows(self, record: Int) -> Bool:
        """Whether a task is one of an execute or finish event, not the
        setup around them."""
        var stage = self.stage[record >> _TASK_BITS]
        return stage == STAGE_EXECUTE or stage == STAGE_FINISH

    def _share(mut self):
        """Work for a second thread: offer the schedule to the crew, whose
        threads each take one queued task at a time, of whichever open
        schedule has one, and are bound to none of them. Until then every
        task runs on the caller, so the caller alone gets here."""
        self.shared = True
        trace_path("schedule.shared")
        ref serving = Pointer[_Crew, MutAnyOrigin](
            unsafe_from_address=self.crew
        )[]
        if serving.spawned.load() == 0:
            serving.spawn(self.crew)
        var step: _Entry = _step[Self.P]
        var queued: _Entry = _queued[Self.P]
        self.slot = serving.open_schedule(
            Int(Pointer(to=self)),
            Pointer(to=step).unsafe_bitcast[Int]()[],
            Pointer(to=queued).unsafe_bitcast[Int]()[],
            self.stamp,
        )

    def _complete_dependency(mut self, event: Int):
        """One dependency of `event` finished: schedule it when it was the
        last."""
        var base = Int(self.finished_dependencies.unsafe_ptr())
        var done = Int(_counter(base, event).fetch_add(1)) + 1
        if done == self.total_dependencies[event]:
            self._schedule(event)

    def _finish(mut self, event: Int):
        """Complete a dependency of every parent; a complete event also
        completes its pipeline."""
        for k in range(len(self.parents[event])):
            var parent = self.parents[event][k]
            self._complete_dependency(parent)
        if self.stage[event] == STAGE_COMPLETE:
            _ = self.completed_pipelines.fetch_add(1)
        if self.one_event:
            # Its parents became ready while it held the turn.
            self._next_turn()

    def _finish_task(mut self, event: Int):
        """Count a finished task; the event's last task finishes it. A
        finish event whose round of finalize tasks just ended first runs
        their serial step (`finish_finalize`), which may start another
        round instead."""
        var base = Int(self.finished_tasks.unsafe_ptr())
        var done = Int(_counter(base, event).fetch_add(1)) + 1
        if done == self.total_tasks[event]:
            if self.stage[event] == STAGE_FINISH and done > 1:
                try:
                    self._pipelines()[self.pipeline[event]].finish_finalize()
                    if self._insert_finalize_tasks(event):
                        return
                except e:
                    self._fail(e)
                    return
            self._finish(event)

    def _insert_finalize_tasks(mut self, event: Int) raises -> Bool:
        """After a finish event's finalize, or a round's serial step: the
        tasks of the next round of its finalize work, as more tasks of the
        finish event, round task t queued as index t + 1 (index 0 is
        finalize itself). The finish event finishes, and its parents'
        dependencies complete, only after every round. Whether a round
        started."""
        ref pipeline = self._pipelines()[self.pipeline[event]]
        var tasks = pipeline.finalize_tasks()
        if tasks == 0:
            return False
        if tasks > pipeline.max_finalize_tasks():
            raise Error("more finalize tasks than max_finalize_tasks")
        # Set before any is queued: no task of this round can finish
        # before the count includes it.
        self.total_tasks[event] += tasks
        self.round_tasks[event] = tasks
        for t in range(tasks):
            if not self._push((event << _TASK_BITS) | (t + 1)):
                return True
        return True

    def _dequeue(mut self) -> Int:
        """The next queued task, or -1."""
        var sequences = Int(self.sequences.unsafe_ptr())
        while True:
            var position = self.head.load()
            var slot = Int(position) & self.mask
            var filled = _counter(sequences, slot).load() - (position + 1)
            if filled < 0:
                # Empty, or its task still being written.
                return -1
            if filled == 0 and self.head.compare_exchange(
                position, position + 1
            ):
                var record = _counter(
                    Int(self.records.unsafe_ptr()), slot
                ).load()
                _counter(sequences, slot).store(position + Int64(self.mask + 1))
                if not self.shared and self._processes_rows(Int(record)):
                    self.waiting -= 1
                return Int(record)

    def _run_task(mut self, record: Int):
        var event = record >> _TASK_BITS
        var task = record & ((1 << _TASK_BITS) - 1)
        ref pipeline = self._pipelines()[self.pipeline[event]]
        var stage = self.stage[event]
        # One of several tasks of its event (an execute task, or a task of
        # a finalize round): the work it starts stays on this thread.
        var was = in_shared_task()
        var shared = (
            stage == STAGE_EXECUTE and self.total_tasks[event] > 1
        ) or (
            stage == STAGE_FINISH and task > 0 and self.round_tasks[event] > 1
        )
        if shared != was:
            set_shared_task(shared)
        try:
            # Every task may add to the query's tables: the memory limit is
            # checked before each, and crossing it fails the query.
            check_memory()
            if stage == STAGE_INITIALIZE:
                pipeline.initialize()
            elif stage == STAGE_EXECUTE:
                pipeline.execute(task)
            elif stage == STAGE_PREPARE_FINISH:
                pipeline.prepare_finalize()
            elif task > 0:
                pipeline.finalize_task(task - 1)
            else:
                pipeline.finalize()
                _ = self._insert_finalize_tasks(event)
        except e:
            if shared != was:
                set_shared_task(was)
            self._fail(e)
            return
        if shared != was:
            set_shared_task(was)
        self._finish_task(event)

    def _fail(mut self, e: Error):
        """Record a failure: the first error is the query's; the failed event
        never finishes, so every worker stops."""
        var none = Int64(0)
        if self.failed.compare_exchange(none, Int64(1)):
            self.error = String(e)

    def work_on_tasks(mut self):
        """Run queued tasks until the schedule is done. With no task queued,
        the tasks left are running on other threads: meanwhile run a queued
        task of a schedule nested in them or started beside this one, or
        the jobs they post to the crew, else yield."""
        var crew = Int(_current_crew().load())
        while not self.finished():
            var record = self._dequeue()
            if record >= 0:
                self._run_task(record)
                continue
            if crew != 0:
                ref helping = Pointer[_Crew, MutAnyOrigin](
                    unsafe_from_address=crew
                )[]
                if helping.step(self.slot, self.stamp) or helping._help(-1):
                    continue
            _ = external_call["sched_yield", Int32]()


def _step[P: SchedulablePipeline](address: Int) abi("C") -> Int:
    """One queued task of the schedule at `address`, run on this thread:
    1 when one was queued. A crew thread with nothing of its own to do
    takes the tasks of every open schedule this way, one at a time."""
    ref executor = Pointer[_Executor[P], MutAnyOrigin](
        unsafe_from_address=address
    )[]
    var record = executor._dequeue()
    if record < 0:
        return 0
    executor._run_task(record)
    return 1


def _queued[P: SchedulablePipeline](address: Int) abi("C") -> Int:
    """1 when the schedule at `address` has a task queued."""
    ref executor = Pointer[_Executor[P], MutAnyOrigin](
        unsafe_from_address=address
    )[]
    return 1 if executor.tail.load() > executor.head.load() else 0


def run_pipelines[
    P: SchedulablePipeline
](
    mut pipelines: List[P],
    metas: List[MetaPipeline],
    parallel: Bool = True,
    one_event: Bool = False,
) raises:
    """Schedule `pipelines` (pipeline p is MetaPipeline `metas[p]`) as
    events and run their tasks on the crew's threads and the caller
    until every pipeline completes; re-raise the first task error.
    `parallel=False` runs every task on the caller, in the order the
    events schedule them. `one_event` runs one event at a time, its tasks
    on every thread, the others waiting their turn in the order they
    became ready: what one pipeline does is then all that runs, as an
    execution report records it."""
    if len(pipelines) != len(metas):
        raise Error("one MetaPipeline per pipeline")
    if len(pipelines) == 0:
        return
    var stages = build_pipeline_schedule(metas)
    var executor = _Executor[P](pipelines, stages)
    executor.one_event = one_event
    # A query runs its schedules one after another: one starting while
    # another runs was started inside that one's task, whose thread then
    # waits on it.
    if _running_schedules().fetch_add(1) > 0:
        trace_path("schedule.nested")
    if not parallel or configured_workers() <= 1:
        executor.schedule_events()
        executor.work_on_tasks()
    else:
        var borrowed = Crew.start()
        var crew = Int(_current_crew().load())
        executor.crew = crew
        executor.schedule_events()
        executor.work_on_tasks()
        if executor.slot >= 0:
            Pointer[_Crew, MutAnyOrigin](
                unsafe_from_address=crew
            )[].close_schedule(executor.slot)
        borrowed.release()
    _ = _running_schedules().fetch_sub(1)
    if executor.failed.load() != 0:
        raise Error(executor.error)
    if executor.completed_pipelines.load() < Int64(len(pipelines)):
        raise Error("pipeline schedule stopped before completing")
