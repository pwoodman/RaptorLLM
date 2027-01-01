"""Cross-worktree reservations, sensor sampling and paired-run statistics."""

import json
import math
import os
import random
import statistics
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

# Only named trials are allowed to reach a child process. Keep precision trials
# separate from candidates eligible for automatic selection.
EXPERIMENTS = {
    "step-trace": {"RAPTOR_STEP_TRACE": "1"},
    "ranked-lookup": {"RAPTOR_RANKED_LOOKUP": "1"},
    "recycle-miss": {"RAPTOR_RECYCLE_MISS": "1"},
    **{f"fixed-{i}": {"RAPTOR_FIXED_DEPTH": str(i)} for i in (1, 2, 3)},
}

# Opt-in benchmark comparisons. Never eligible for automatic deployment.
PERF_TRIALS = {
    "q4-rows": {"RAPTOR_VK_Q4_ROWS": "1"},
    "dense-local": {"RAPTOR_EMBD_VRAM": "1", "RAPTOR_VK_SPLIT": "1", "RAPTOR_VK_COOP_IQ3_LDS": "1", "RAPTOR_VK_VERIFY": "q4k"},
    "dense-rows": {"RAPTOR_VK_Q4_ROWS": "1", "RAPTOR_VK_SPLIT": "2", "RAPTOR_VK_COOP_IQ3_LDS": "1"},
    "staged-batch": {"RAPTOR_QWEN4_KEEP_STAGED": "1", "RAPTOR_QWEN4_DOWN_BATCH": "1", "RAPTOR_QWEN4_SPLIT": "5"},
    "iq3-lds": {"RAPTOR_VK_COOP_IQ3_LDS": "1"},
    "keep-staged": {"RAPTOR_QWEN4_KEEP_STAGED": "1"},
    "balance": {"RAPTOR_CACHE_BALANCE": "1"},
    "fill-overlap": {"RAPTOR_QWEN4_FILL_OVERLAP": "1"},
    "pair": {"RAPTOR_VK_PAIR": "1"},
    "depth-yield": {"RAPTOR_DEPTH_YIELD": "1"},
}

# Only these presets are recognized by the runtime tuner.
TRIALS = {
    "lru": {"RAPTOR_CACHE_BONUS": "0"},
    "frequency": {"RAPTOR_CACHE_BONUS": "12"},
    "unfused": {"RAPTOR_FUSED_RESIDUAL": "0"},
    "small-batch": {"RAPTOR_PREFILL_CHUNK": "128"},
    "large-batch": {"RAPTOR_PREFILL_CHUNK": "512"},
    "q8": {"RAPTOR_KV_QUANT": "q8"},
    "mixed": {"RAPTOR_KV_QUANT": "k8v4"},
    "host-10g": {"RAPTOR_QWEN4_GTT_EXPERTS_MB": "10240"},
    "host-12g": {"RAPTOR_QWEN4_GTT_EXPERTS_MB": "12288"},
    "vk-verify-q4k": {"RAPTOR_VK_VERIFY": "q4k"},
    "vk-verify": {"RAPTOR_VK_VERIFY": "1"},
    "vk-dot": {"RAPTOR_VK_COOP": "0"},
    "vk-sparse-bt4": {"RAPTOR_VK_SPARSE_BT4": "1"},
    "vk-rank": {"RAPTOR_VK_RANK_CACHE": "1"},
    "vk-rank-depth-1": {"RAPTOR_VK_RANK_CACHE": "1", "RAPTOR_MTP_DRAFTS": "1"},
    "single-off": {"RAPTOR_VK_SINGLE": "0"},
    "split-8": {"RAPTOR_QWEN4_PREFILL_SPLIT": "8"},
    **{f"depth-{i}": {"RAPTOR_MTP_DRAFTS": str(i)} for i in (1, 2, 3)},
}


@contextmanager
def reservation(timeout=0):
    # The OS releases this even if the runner crashes. Never unlink a locked inode.
    path = Path(tempfile.gettempdir()) / "raptor-vulkan-benchmark.lock"
    with path.open("a+b") as handle:
        handle.seek(0)
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(1, remaining))
        yield


def sample():
    if os.name != "nt":
        raise RuntimeError("Automatic idle checks require Windows performance counters")
    # Report unknown sensors as null. LibreHardwareMonitor is optional.
    command = r"""
$other=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='python3.exe' OR Name='decode_study.exe' OR Name='drive_train.exe' OR Name='raptor-cli.exe' OR Name='RaptorLLM.exe' OR Name='raptor-server.exe'" | Where-Object { $_.Name -notlike 'python*' -or
    $_.CommandLine -match '(?:^|[/\\\s])decode_study\.py(?:\s|$)' }).Count
$cpu=(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
$gpu=(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine | Measure-Object UtilizationPercentage -Maximum).Maximum
$mem=(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object DedicatedUsage -Sum).Sum
$s=Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor -ErrorAction SilentlyContinue | Where-Object Identifier -match 'gpu'
$t=($s | Where-Object SensorType -eq Temperature | Measure-Object Value -Maximum).Maximum
$c=($s | Where-Object { $_.SensorType -eq 'Clock' -and $_.Name -match 'Core' } | Measure-Object Value -Maximum).Maximum
@{other_runners=$other;cpu=$cpu;gpu=$gpu;dedicated_bytes=$mem;temperature_c=$t;core_mhz=$c} | ConvertTo-Json -Compress
"""
    data = json.loads(
        subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-Command", command],
            timeout=25,
            stderr=subprocess.DEVNULL,
        )
    )
    if any(data[k] is None for k in ("cpu", "gpu", "dedicated_bytes")):
        raise ValueError("Could not measure idle state")
    return data


def idle(seconds):
    deadline = time.monotonic() + seconds
    while True:
        sensors = sample()
        if (
            not sensors.get("other_runners")
            and sensors["cpu"] <= 35
            and sensors["gpu"] <= 20
            and sensors["dedicated_bytes"] < 2 * 1024**3
        ):
            return sensors
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU or CPU busy: {sensors}")
        time.sleep(3)


class ShadowGate:
    """Replay a single request in order. No text, token IDs or cross-request state."""

    def __init__(self):
        self.buckets = {}

    @staticmethod
    def rate(probabilities, ms, remaining):
        if remaining < 1 or not math.isfinite(ms) or ms <= 0:
            return None
        progress = survival = 1.0
        for p in probabilities[:remaining - 1]:
            if not 0 <= p <= 1:
                return None
            survival *= p
            progress += survival
        return progress * 1000 / ms

    def observe(self, step, remaining):
        """Predict before updating. Never extrapolate verification time to unseen widths."""
        source = step["source"]
        depth = step["proposed"]
        elapsed = step["step_ms"]
        if not 0 < elapsed < math.inf or not 0 <= step["accepted"] <= step["verified"] <= depth:
            return None
        band = min(step["context"] // 2048, 8)
        local, coarse = [self.buckets.setdefault((step["active_slots"], key), {}) for key in (band, None)]

        def estimate(key):
            fine = local.get(key)
            return fine if fine and fine[0] >= 32 else coarse.get(key, (0, 0.0))

        def probability(i):
            trials, good = estimate((source, "position", i))
            return (good + 1) / (trials + 2)

        probabilities = [probability(i) for i in range(depth)]
        rates = {}
        for k in range(depth + 1):
            count, ms = estimate((source if k else "plain", "cost", k))
            if count >= 32 and all(estimate((source, "position", i))[0] >= 32 for i in range(k)):
                rate = self.rate(probabilities[:k], ms / count, remaining)
                if rate is not None:
                    rates[k] = rate
        winner = depth
        if depth in rates:
            best = max(rates, key=rates.get)
            if rates[best] > rates[depth] * 1.05:
                winner = best

        def add(key, value):
            for table in (local, coarse):
                n, total = table.get(key, (0, 0.0))
                # Effective window of 64 observations for a changing request.
                keep = min(1.0, 63 / max(n, 1))
                table[key] = (n * keep + 1, total * keep + value)

        for i in range(step["verified"]):
            add((source, "position", i), int(i < step["accepted"]))
        if step["next"] is not None:
            add((source, "cost", depth), elapsed)
        return dict(confidence=probabilities, shadow_depth=winner, predicted_tps=rates)


def paired(rows, key):
    """Bootstrap whole ABBA blocks. A single block has no useful interval."""
    if not rows or len(rows) % 4:
        raise ValueError("Incomplete block")
    changes = []
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        if "".join(r["variant"] for r in block) != "ABBA":
            raise ValueError("Expected ABBA")
        changes.append(
            statistics.mean(
                block[b][key] / block[a][key] - 1 for a, b in ((0, 1), (3, 2))
            )
        )
    rng = random.Random(42)
    interval = None
    if len(changes) >= 3:
        draws = sorted(
            statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(2000)
        )
        interval = [draws[49], draws[1949]]
    return {
        "mean_fraction": statistics.mean(changes),
        "blocks": len(changes),
        "interval95": interval,
    }
