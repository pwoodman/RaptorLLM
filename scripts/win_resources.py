"""Optional Windows child-process counters for gpu_bench.

Sampled peaks can miss brief allocations. The scope is the CLI PID throughout
its lifetime, including startup, load and unload. CPU is normalized across
logical processors. GPU utilization is the busiest engine per sample, and
process GPU memory is summed across adapters. No sensor launches a subprocess.
"""
import ctypes as c
import math
import os
import subprocess
import threading
import time
from contextlib import ExitStack

INTERVAL = 0.5
GPU = {
    "gpu_pct": r"\GPU Engine(*)\Utilization Percentage",
    "dedicated_bytes": r"\GPU Process Memory(*)\Dedicated Usage",
    "shared_bytes": r"\GPU Process Memory(*)\Shared Usage",
}
METRICS = ("cpu_pct", "working_set_bytes", "private_bytes", *GPU)
DWORD, HANDLE = c.c_uint32, c.c_void_p


class Memory(c.Structure):
    """PROCESS_MEMORY_COUNTERS_EX (psapi.h)."""

    _fields_ = [("size", DWORD), ("faults", DWORD)] + [
        (name, c.c_size_t) for name in (
            "peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged",
            "nonpaged", "pagefile", "peak_pagefile", "private",
        )
    ]


class Value(c.Structure):
    _fields_ = [("status", DWORD), ("number", c.c_double)]


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", Value)]


def function(library, name, *types):
    f = getattr(library, name)
    f.restype = DWORD
    f.argtypes = types
    return f


def require_ok(status):
    if status:
        raise OSError(f"PDH status 0x{status:08X}")


def formatted(read, counter, prefix):
    # PdhGetFormattedCounterArrayW sizes a wildcard result in bytes. Active
    # instance counts can change, so retry the size query once on MORE_DATA.
    more_data, as_double = 0x800007D2, 0x200
    for _ in range(2):
        size, count = DWORD(), DWORD()
        args = counter, as_double, c.byref(size), c.byref(count)
        status = read(*args, None)
        if status != more_data:
            require_ok(status)
            return []
        buf = c.create_string_buffer(size.value)
        status = read(*args, buf)
        if status == more_data:
            continue
        require_ok(status)
        items = (Item * count.value).from_buffer(buf)
        return [item.value.number for item in items
                if item.name and item.name.startswith(prefix) and item.value.status in (0, 1)
                and math.isfinite(item.value.number) and item.value.number >= 0]
    raise OSError("PDH instance list changed during both reads")


def read_gpu(stack, pid, errors):
    pdh = c.WinDLL("pdh")
    query = HANDLE()
    create = function(pdh, "PdhOpenQueryW", c.c_wchar_p, c.c_size_t, c.POINTER(HANDLE))
    close = function(pdh, "PdhCloseQuery", HANDLE)
    add = function(pdh, "PdhAddEnglishCounterW", HANDLE, c.c_wchar_p, c.c_size_t, c.POINTER(HANDLE))
    collect = function(pdh, "PdhCollectQueryData", HANDLE)
    read = function(pdh, "PdhGetFormattedCounterArrayW", HANDLE, DWORD, c.POINTER(DWORD), c.POINTER(DWORD), HANDLE)
    require_ok(create(None, 0, c.byref(query)))
    stack.callback(close, query)
    counters = {}
    for name, path in GPU.items():
        counter = HANDLE()
        status = add(query, path, 0, c.byref(counter))
        if status:
            errors.add(f"{name} unavailable, PDH status 0x{status:08X}")
        else:
            counters[name] = counter
    prefix = f"pid_{pid}_"
    primed = False

    def sample(values):
        nonlocal primed
        if not counters:
            return
        require_ok(collect(query))
        for name, counter in counters.items():
            if name == "gpu_pct" and not primed:
                continue  # Rate counters require two collections.
            try:
                data = formatted(read, counter, prefix)
                if data:
                    values[name].append(max(data) if name == "gpu_pct" else int(sum(data)))
            except OSError as exc:
                errors.add(f"{name} {exc}")
        primed = True

    return sample


def read_host(stack, pid, errors):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    acquire = function(kernel, "OpenProcess", DWORD, DWORD, DWORD)
    acquire.restype = HANDLE
    close = function(kernel, "CloseHandle", HANDLE)
    times = function(kernel, "GetProcessTimes", HANDLE, *([c.POINTER(c.c_uint64)] * 4))
    memory = function(kernel, "K32GetProcessMemoryInfo", HANDLE, c.POINTER(Memory), DWORD)
    process = acquire(0x0400 | 0x0010, 0, pid)  # QUERY_INFORMATION and VM_READ
    if not process:
        raise c.WinError(c.get_last_error())
    stack.callback(close, process)
    cores = os.cpu_count()
    previous = None

    def sample(values):
        nonlocal previous
        mem = Memory()
        mem.size = c.sizeof(mem)
        if memory(process, c.byref(mem), mem.size):
            values["working_set_bytes"].append(mem.working_set)
            values["private_bytes"].append(mem.private)
        else:
            errors.add(f"GetProcessMemoryInfo error {c.get_last_error()}")
        stamps = [c.c_uint64() for _ in range(4)]
        if times(process, *(c.byref(stamp) for stamp in stamps)):
            now = time.monotonic()
            used = stamps[2].value + stamps[3].value  # 100-ns units
            if previous and cores and now > previous[0]:
                values["cpu_pct"].append((used - previous[1]) / 1e5 / (now - previous[0]) / cores)
            previous = now, used
        else:
            errors.add(f"GetProcessTimes error {c.get_last_error()}")

    return sample


def monitor(pid, stop, values, errors, ticks):
    with ExitStack() as stack:
        readers = []
        for source, init in (("host", read_host), ("GPU", read_gpu)):
            if stop.is_set():
                break
            try:
                readers.append((source, init(stack, pid, errors)))
            except (OSError, AttributeError) as exc:
                errors.add(f"{source} {exc}")
        while readers and not stop.is_set():
            started = time.monotonic()
            ticks.append(started)
            for source, reader in readers:
                try:
                    reader(values)
                except (ValueError, OSError) as exc:
                    errors.add(f"{source} {exc}")
            stop.wait(max(0, INTERVAL - (time.monotonic() - started)))


def capture(cmd, *, env, timeout):
    """Run one command like subprocess.run(capture_output=True), plus resource data."""
    values = {k: [] for k in METRICS}
    errors, ticks = set(), []
    stop = threading.Event()
    worker = None
    started = time.monotonic()
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        try:
            if os.name == "nt":
                thread = threading.Thread(target=monitor, args=(child.pid, stop, values, errors, ticks))
                try:
                    thread.start()
                    worker = thread
                except RuntimeError as exc:
                    errors.add(f"Sampling unavailable, {exc}")
            else:
                errors.add("Windows counters unavailable on this platform")
            out, err = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            child.kill()
            exc.stdout, exc.stderr = child.communicate()
            raise
        except BaseException:
            child.kill()
            raise
        finally:
            duration = time.monotonic() - started
            stop.set()
            if worker:
                worker.join()
    metrics = {}
    missing = {}
    for name, series in values.items():
        metrics[name] = {"samples": len(series), "peak": max(series, default=None),
                         "mean": round(sum(series) / len(series), 3) if series else None}
        if not series:
            missing[name] = ("No valid PID counter instance" if name in GPU
                             else "No valid process sample" if name != "cpu_pct" else "No valid CPU interval")
    return subprocess.CompletedProcess(cmd, child.returncode, out, err), {
        "pid": child.pid, "duration_s": round(duration, 4), "interval_ms": round(INTERVAL * 1000),
        "samples": len(ticks), "metrics": metrics, "errors": sorted(errors), "missing": missing,
    }
