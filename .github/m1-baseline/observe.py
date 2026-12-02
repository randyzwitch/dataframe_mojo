"""Run one build stage on a disposable runner, recording usage without changing VM settings."""
import ctypes
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time


def rows_for_group(snapshot, group):
    rows = []
    for line in snapshot.splitlines():
        fields = line.strip().split(None, 4)
        if len(fields) == 5:
            pid, ppid, pgid, rss = map(int, fields[:4])
            rows.append((pid, ppid, pgid, rss, Path(fields[4]).name))
    wanted = {group} | {row[0] for row in rows if row[2] == group}
    while True:
        children = {row[0] for row in rows if row[1] in wanted} - wanted
        if not children:
            break
        wanted |= children
    return [row for row in rows if row[0] in wanted]


def sample(group, lib):
    listing = subprocess.check_output(["/bin/ps", "-Ao", "pid=,ppid=,pgid=,rss=,comm="], text=True)
    items = []
    for pid, _, _, rss, name in rows_for_group(listing, group):
        record = dict(pid=pid, name=name, rss_bytes=rss * 1024)
        info = ctypes.create_string_buffer(1024)
        if lib.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
            # sys/resource.h rusage_info_v0: UUID[16], then uint64_t fields.
            record["footprint_bytes"] = (ctypes.c_uint64 * 10).from_buffer(info, 16)[7]
        else:
            record["rusage_errno"] = ctypes.get_errno()
        items.append(record)
    pressure = subprocess.run(["/usr/bin/memory_pressure", "-Q"], capture_output=True, text=True)
    percent = re.search(r"free percentage:\s*(\d+)%", pressure.stdout, re.I)
    swap = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True)
    return dict(processes=items, tree_rss_bytes=sum(p["rss_bytes"] for p in items),
                available_percent=int(percent[1]) if percent else None, swap=swap.stdout.strip())


def observe(command, stage, cwd, env, minutes):
    stage.mkdir()
    cmd = list(map(str, command))
    (stage / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    print(shlex.join(cmd), flush=True)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    started = time.monotonic()
    peak = 0
    expired = False
    with (stage / "output.log").open("w") as log, (stage / "memory.jsonl").open("w") as samples:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > 60 * minutes:
                    expired = True
                    break
                row = sample(proc.pid, lib)
                row["seconds"] = round(elapsed, 3)
                samples.write(json.dumps(row) + "\n")
                samples.flush()
                peak = max(peak, row["tree_rss_bytes"])
                if int(elapsed) // 30 != int(max(0, elapsed - 2.1)) // 30 or elapsed < 1:
                    print(f"{stage.name}: {elapsed:.0f}s, peak tree RSS {peak / 2**30:.2f} GiB, swap {row['swap']}", flush=True)
                time.sleep(2)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
            elapsed = round(time.monotonic() - started, 3)
            receipt = dict(exit=proc.returncode, timeout=expired, seconds=elapsed, peak_tree_rss_bytes=peak)
            (stage / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(stage.name, receipt, flush=True)
    if expired or proc.returncode:
        subprocess.run(["tail", "-n", "35", stage / "output.log"])
        raise RuntimeError(f"{stage.name} failed; see output.log and result.json")
