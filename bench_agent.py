#!/usr/bin/env python3
"""
bench_agent.py - Single-host storage benchmark agent.

Measures the storage visible at ONE point in a stack, runs a curated set of
workload profiles, and emits a single JSON document. Knows nothing about
topology, layers, or other nodes - those are metadata fields filled by a
wrapper/orchestrator later.

Design contract:
  - Input:  profiles to run, target path, mode, a few overrides
  - Core:   run fio per (profile x durability x repeat), capture full metrics
  - Output: one JSON document to stdout (or -o file)
  - Does NOT render tables, write reports, or know about the wider environment

Multi-node use (Slurm): launch one agent per node, pass a shared --run-id so
the per-node JSON records can be correlated during later analysis. Each agent
measures locally and is unaware of its peers.

Usage:
    ./bench_agent.py -d /mnt/target --mode medium -o results.json
    ./bench_agent.py -d /mnt/target --mode short --profiles seq_write,rand_write
    srun ... ./bench_agent.py -d /mnt/scratch --mode long --run-id $SLURM_JOB_ID

Requirements: fio, python3.7+
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import List, Optional


# =============================================================================
# CONTENTS  (sections in file order)
#
#   DIAGNOSTICS        log / warn / die - all to stderr (stdout = JSON only)
#   FIO PARAMETER MODEL  FIXED_FIO_ARGS + dict->args translator
#   PROFILES           the workload patterns (edit to add/change a workload)
#   MODES              quick / operating / limit (edit to change sweep shape)
#   CONFIG             this run's resolved parameters
#   RECORD             the output schema - one row per testxdirectionxrepeat
#   SETUP              fio check, engine detect, O_DIRECT probe, cache check
#   FIO EXECUTION      resolve_fio_params, run_fio, extract_metrics
#   TEST PLAN          build_plan (profilexsweep->tests), build_fio_params
#   RUN                make_record, run_plan (the execution loop)
#   OUTPUT             emit (the JSON document)
#   CLI                parse_args, build_config, main
#
# To change WHAT is measured, edit PROFILES and MODES - nothing else moves.
# =============================================================================


# =============================================================================
# DIAGNOSTICS  (stderr only - stdout is reserved for the JSON document)
# =============================================================================

def log(msg: str) -> None:
    print(f"[agent] {msg}", file=sys.stderr)

def warn(msg: str) -> None:
    print(f"[warn]  {msg}", file=sys.stderr)

def die(msg: str) -> None:
    print(f"[error] {msg}", file=sys.stderr)
    sys.exit(1)


# =============================================================================
# FIO PARAMETER MODEL
# All fio parameters live here in one visible place, separated by kind:
#
#   FIXED_FIO_ARGS   - harness flags, identical for every run. How the agent
#                      talks to fio, not part of the test design.
#   per-test params  - the workload definition (rw, bs, numjobs, iodepth, etc).
#                      Assembled by build_fio_params() from a Test; this is the
#                      dict you inspect to see exactly what a test does.
#   resolved params  - depend on the environment (filename, engine, direct,
#                      size, runtime, output). Filled in by run_fio at run time.
#
# fio_params_to_args() turns the merged dict into a command line. Because the
# parameters are data, the agent can PRINT the exact fio command for any test
# without running it (see --dry-run).
# =============================================================================

# Harness flags - same for every fio invocation.
FIXED_FIO_ARGS = {
    "time_based":     None,      # None = valueless flag (just --time_based)
    "group_reporting": None,
    "name":           "bench",
    "output-format":  "json",
}


def fio_params_to_args(params: dict) -> List[str]:
    """
    Turn a {param: value} dict into a fio argument list.
    A value of None emits a bare flag (--time_based); otherwise --key=value.
    """
    args = []
    for key, value in params.items():
        if value is None:
            args.append(f"--{key}")
        else:
            args.append(f"--{key}={value}")
    return args


# =============================================================================
# WORKLOAD PROFILES
# Each profile is a named, justified fio pattern covering one corner of the
# IO space. Together they bracket "anything" - a real workload can be matched
# to whichever profile it resembles after the fact.
#
# To add or change a profile, edit this list. Nothing else needs to change.
#
# durability:
#   "scratch" - writes return when the stack accepts them (throughput view)
#   "sync"    - fdatasync after each write (durable view; checkpoint-relevant)
#   "both"    - run the profile twice, once each (writes only; reads ignore it)
# =============================================================================

@dataclass(frozen=True)
class Profile:
    name:        str
    rw:          str          # fio rw mode: read/write/randread/randwrite/randrw
    block_size:  str
    durability:  str = "scratch"   # scratch | sync | both
    rwmixread:   Optional[int] = None  # only for randrw
    description: str = ""


PROFILES = {
    "seq_read": Profile(
        "seq_read", "read", "1m", "scratch",
        description="Large sequential read - dataset load, streaming input. Bandwidth ceiling."),

    "seq_write": Profile(
        "seq_write", "write", "1m", "both",
        description="Large sequential write - checkpoint/restart. Scratch + durable."),

    "rand_read": Profile(
        "rand_read", "randread", "4k", "scratch",
        description="Small random read - IOPS/latency bound, metadata-like access."),

    "rand_write": Profile(
        "rand_write", "randwrite", "4k", "both",
        description="Small random write - IOPS bound. Scratch + durable."),

    "mixed": Profile(
        "mixed", "randrw", "16k", "scratch", rwmixread=70,
        description="70/30 mixed read/write - typical application I/O."),

    "lat_floor": Profile(
        "lat_floor", "randread", "4k", "scratch",
        description="QD1 single-job latency floor - honest per-layer round-trip cost."),
}


# =============================================================================
# MODES
# Control concurrency, runtime, and repeat count. Same profiles, different
# intensity. short = smoke test, medium = default, long = thorough sweep.
#
# Modes are organized around INTENT - the question a run answers - not just
# duration. The concurrency sweep shape differs by intent:
#
#   quick      "does it work, rough ballpark?"  - minimal points, 1 repeat
#   operating  "what's the usable performance?" - sweep up to/just past the knee
#   limit      "where does it fall over?"        - push deliberately into saturation
#
# Each mode defines:
#   runtime  - seconds per individual fio run (override with --runtime)
#   repeat   - how many times each test is run (median + spread computed later)
#   jobs     - numjobs values to sweep (parallelism from separate workers)
#   iodepth  - queue depths to sweep (outstanding I/Os per worker)
# Total outstanding I/O = jobs x iodepth. lat_floor always pins to 1x1.
# =============================================================================

@dataclass(frozen=True)
class Mode:
    name:    str
    runtime: int
    repeat:  int
    jobs:    List[int]
    iodepth: List[int]


MODES = {
    # ~5 min: smoke test. Two points, single run. "Does it run, rough numbers?"
    "quick": Mode(
        "quick", runtime=15, repeat=1,
        jobs=[1, 4], iodepth=[1, 8]),

    # ~45 min: DEFAULT. Sweep the usable range up to and just past the knee.
    # This is the "performance you can plan around" run - resolution where it
    # matters, 3 repeats for a stable median in noisy/virtualized environments.
    # Deliberately stops short of deep saturation (that's what 'limit' is for).
    "operating": Mode(
        "operating", runtime=30, repeat=3,
        jobs=[1, 4], iodepth=[1, 8, 32]),

    # ~1-2 hr: push into saturation on purpose to find the breaking point.
    # Fewer repeats (you want the shape of collapse, not a precise median) but
    # high concurrency. Expect huge tail latencies at the top - that's the data.
    "limit": Mode(
        "limit", runtime=30, repeat=2,
        jobs=[1, 8, 32], iodepth=[1, 16, 64]),
}


# =============================================================================
# CONFIG  (this run's parameters)
# =============================================================================

@dataclass
class Config:
    target_dir:  Path
    mode:        Mode
    profiles:    List[Profile]
    file_size:   str
    use_direct:  bool
    run_id:      str
    output:      Optional[Path]
    ramp_time:   int = 0      # warm-up seconds before measurement (0 = none)

    # Resolved during setup
    direct:        bool = False
    engine:        str = "psync"
    mem_total_gb:  float = 0.0     # host RAM, for the cache-vs-filesize check
    caches_dropped: bool = False   # whether we can drop page cache (root)

    @property
    def bench_target(self) -> Path:
        return self.target_dir / "bench_agent_testfile"


# =============================================================================
# RESULT RECORD  (the durable artifact - one per test x durability x repeat)
# This schema is the contract. Metadata fields are present but blank now;
# a wrapper fills host/layer/appliance later. Keep it flat and JSON-friendly.
# =============================================================================

@dataclass
class Record:
    # -- Metadata (wrapper fills these later; agent supplies what it cheaply can)
    run_id:          str
    hostname:        str
    layer:           str = ""        # e.g. baremetal-nfs, vm-qcow2, vm-client
    appliance_id:    str = ""        # which storage backend
    config_version:  str = ""        # bump when tuning changes
    timestamp:       str = ""

    # -- Test identity
    profile:         str = ""
    description:     str = ""
    rw:              str = ""
    block_size:      str = ""
    durability:      str = ""        # scratch | sync
    numjobs:         int = 0
    iodepth:         int = 0
    direction:      str = ""         # read | write (which side of the result)
    run_number:      int = 0

    # -- Environment
    fio_version:     str = ""
    engine:          str = ""
    direct:          bool = False
    runtime_s:       int = 0
    ramp_time_s:     int = 0
    file_size:       str = ""
    # -- Cache context - lets you later filter for runs where the working set
    # exceeded RAM (cache-valid) vs runs that may have been served from cache.
    mem_total_gb:    float = 0.0
    file_exceeds_ram: bool = False   # was the test file >= 2x host RAM?
    caches_dropped:  bool = False    # page cache dropped before this run?

    # -- Metrics
    ok:              bool = False
    bw_mbs:          Optional[float] = None
    iops:            Optional[float] = None
    lat_mean_us:     Optional[float] = None
    # Full completion-latency percentile array, microseconds.
    # Keyed by percentile string as fio reports it (e.g. "99.000000").
    clat_pct_us:     dict = field(default_factory=dict)
    error:           str = ""


# =============================================================================
# SETUP
# =============================================================================

def io_uring_usable(target_dir: Path) -> tuple:
    """
    Definitively test whether io_uring works *right now on target_dir*, by
    running a tiny real fio job there with --ioengine=io_uring.

    Returns (ok: bool, reason: str). reason is "" on success, else fio's error.

    Probes the ACTUAL benchmark target, not /tmp, because io_uring support can
    differ by filesystem (e.g. works on local ext4, fails on some NFS). We must
    know whether it works where we'll actually benchmark.

    Catches all three failure modes with one check:
      1. not compiled into fio        -> fio errors immediately
      2. kernel.io_uring_disabled=1/2 -> io_queue_init: Operation not permitted
      3. kernel too old / no support  -> "your kernel doesn't support io_uring"
    """
    probe = target_dir / ".iouring_probe"
    try:
        r = subprocess.run(
            ["fio", "--name=probe", f"--filename={probe}",
             "--ioengine=io_uring", "--rw=randread", "--bs=4k",
             "--size=1m", "--iodepth=4", "--runtime=1", "--time_based",
             "--output-format=json", "--output=/dev/null"],
            capture_output=True, text=True)
        if r.returncode == 0:
            return True, ""
        reason = (r.stderr.strip().splitlines() or ["(no error text)"])[-1]
        return False, reason
    except Exception as e:
        return False, str(e)
    finally:
        probe.unlink(missing_ok=True)


def detect_engine(target_dir: Path) -> str:
    """
    Return best available fio async engine: io_uring > libaio > psync.

    io_uring is only chosen if fio supports it AND the kernel allows it at
    runtime (kernel.io_uring_disabled). If fio has io_uring but the kernel
    forbids it, warn explicitly and fall through to libaio.
    """
    try:
        out = subprocess.run(["fio", "--enghelp"],
                             capture_output=True, text=True)
        text = out.stdout + out.stderr
    except FileNotFoundError:
        die("fio not found. Install it (apt install fio / yum install fio).")

    have = {engine for engine in ("io_uring", "libaio")
            if any(line.strip() == engine for line in text.splitlines())}

    if "io_uring" in have:
        ok, reason = io_uring_usable(target_dir)
        if ok:
            return "io_uring"
        # io_uring is in fio but doesn't work right now - explain why, fall back.
        if "doesn't support" in reason or "not support" in reason:
            warn("io_uring is in fio but the KERNEL does not support it "
                 "(too old, or built without CONFIG_IO_URING). Falling back to libaio.")
        elif "perm" in reason.lower():
            warn("io_uring is in fio but BLOCKED by kernel policy "
                 "(kernel.io_uring_disabled). Falling back to libaio.")
            warn("  To enable: sysctl -w kernel.io_uring_disabled=0 (policy permitting).")
        else:
            warn(f"io_uring is in fio but not usable: {reason}. Falling back to libaio.")

    if "libaio" in have:
        return "libaio"
    if "io_uring" in have:
        warn("No usable async engine (io_uring not working, libaio absent); "
             "using psync. Queue-depth tests will not reflect true async behaviour.")
        return "psync"

    warn("No async engine (io_uring/libaio) found; using psync. "
         "Queue-depth tests will not reflect true async behaviour.")
    return "psync"


def probe_odirect(cfg: Config) -> bool:
    """Return True if O_DIRECT works on the target filesystem."""
    probe = cfg.target_dir / ".odirect_probe"
    try:
        r = subprocess.run(
            ["fio", "--name=probe", f"--filename={probe}", "--rw=write",
             "--bs=4k", "--size=4k", "--direct=1", "--numjobs=1",
             "--output-format=json", "--output=/dev/null"],
            capture_output=True)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        probe.unlink(missing_ok=True)


def read_mem_total_gb() -> float:
    """Total host RAM in GB from /proc/meminfo, or 0.0 if unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 1_048_576  # kB -> GB
    except Exception:
        pass
    return 0.0


def parse_size_to_gb(size: str) -> float:
    """
    Parse an fio-style size string ('4g', '512m', '1t', '2048k') to GB.
    Returns 0.0 if unparseable (the check then just skips, not errors).
    """
    s = size.strip().lower()
    units = {"k": 1 / 1_048_576, "m": 1 / 1024, "g": 1.0, "t": 1024.0}
    try:
        if s and s[-1] in units:
            return float(s[:-1]) * units[s[-1]]
        return float(s) / 1_073_741_824  # bare number = bytes
    except ValueError:
        return 0.0


def check_cache_validity(cfg: Config) -> bool:
    """
    Warn if the test file is small enough to fit in caches.

    The strongest cache defense is a working set that exceeds RAM (and ideally
    every cache in the path). With O_DIRECT this matters less for the local
    page cache, but on NFS/qcow2 layers O_DIRECT is partial, so size is still
    the reliable defense. Returns True if file >= 2x RAM.
    """
    mem_gb  = cfg.mem_total_gb
    file_gb = parse_size_to_gb(cfg.file_size)

    if mem_gb <= 0 or file_gb <= 0:
        return False  # can't assess; leave the flag False

    exceeds = file_gb >= 2 * mem_gb
    if not exceeds:
        warn(f"Test file ({cfg.file_size} ~ {file_gb:.1f} GB) is small relative "
             f"to host RAM ({mem_gb:.1f} GB).")
        warn(f"  Reads may be served from cache - numbers could reflect memory, "
             f"not storage.")
        if not cfg.direct:
            warn(f"  O_DIRECT is NOT active, so caching is likely. Strongly "
                 f"consider -s {int(2 * mem_gb) + 1}g or larger.")
        else:
            warn(f"  O_DIRECT helps locally, but on NFS/qcow2 layers it's partial. "
                 f"For cache-proof numbers use -s {int(2 * mem_gb) + 1}g or larger.")
    return exceeds


def setup(cfg: Config) -> str:
    """Validate target, detect engine, probe O_DIRECT, assess cache risk."""
    cfg.caches_dropped = (os.geteuid() == 0)
    if not cfg.caches_dropped:
        warn("Not root - cannot drop caches between runs; results may include "
             "cache effects. Re-run with sudo for cleaner numbers.")

    if not shutil.which("fio"):
        die("fio not found. Install it (apt install fio / yum install fio).")

    fio_version = subprocess.check_output(["fio", "--version"], text=True).strip()
    log(f"fio: {fio_version}")

    cfg.target_dir.mkdir(parents=True, exist_ok=True)
    probe = cfg.target_dir / ".write_test"
    try:
        probe.touch(); probe.unlink()
    except OSError:
        die(f"Cannot write to {cfg.target_dir} - check permissions/mount.")

    cfg.engine = detect_engine(cfg.target_dir)
    log(f"engine: {cfg.engine}")

    if cfg.use_direct:
        cfg.direct = probe_odirect(cfg)
        log(f"O_DIRECT: {'enabled' if cfg.direct else 'NOT supported, using buffered'}")
        if not cfg.direct:
            warn("O_DIRECT unsupported here (common on NFS/tmpfs). "
                 "Results include client-side cache effects - expected for this layer.")

    # Cache-validity check - the single most important guard for read numbers
    cfg.mem_total_gb = read_mem_total_gb()
    if cfg.mem_total_gb > 0:
        log(f"host RAM: {cfg.mem_total_gb:.1f} GB")
    check_cache_validity(cfg)

    return fio_version


def drop_caches() -> None:
    """Drop page cache between runs (root only). Silences the kernel console msg."""
    if os.geteuid() != 0:
        return
    try:
        printk = Path("/proc/sys/kernel/printk")
        prev = printk.read_text().split()[0]
        printk.write_text("0")
        Path("/proc/sys/vm/drop_caches").write_text("3")
        printk.write_text(prev)
    except Exception:
        pass


# =============================================================================
# FIO EXECUTION
# =============================================================================

def resolve_fio_params(cfg: Config, test_params: dict, output_path: Path) -> dict:
    """
    Merge the three parameter sources into the final fio parameter dict:
      1. FIXED_FIO_ARGS   - harness flags
      2. test_params      - the workload (from build_fio_params)
      3. environment      - filename, engine, direct, size, runtime, output

    Engine is psync for QD1 (pure latency, avoids async overhead) and the
    detected async engine otherwise.
    """
    iodepth = test_params.get("iodepth", 1)
    engine  = "psync" if iodepth == 1 else cfg.engine

    resolved = {
        "filename":  cfg.bench_target,
        "size":      cfg.file_size,
        "runtime":   cfg.mode.runtime,
        "ioengine":  engine,
        "direct":    1 if cfg.direct else 0,
        "output":    output_path,
    }
    # ramp_time discards a warm-up window before measurement starts, excluding
    # cache warm-up from the stats. Only emitted when set (default 0 = off), so
    # the common case is unchanged.
    if cfg.ramp_time > 0:
        resolved["ramp_time"] = cfg.ramp_time
    # Order: fixed harness flags, then workload, then environment.
    # Later keys win on collision (none expected - the sets are disjoint).
    return {**FIXED_FIO_ARGS, **test_params, **resolved}


def run_fio(cfg: Config, test_params: dict) -> Optional[dict]:
    """
    Run fio once from a per-test parameter dict (from build_fio_params).
    Returns parsed jobs[0] dict, or None on failure.
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp = Path(f.name)

    params = resolve_fio_params(cfg, test_params, tmp)
    cmd = ["fio"] + fio_params_to_args(params)

    desc = (f"rw={test_params.get('rw')} bs={test_params.get('bs')} "
            f"j={test_params.get('numjobs')} qd={test_params.get('iodepth')}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            warn(f"fio failed ({desc}): {r.stderr.strip()[:160]}")
            return None
        if not tmp.exists() or tmp.stat().st_size == 0:
            warn(f"fio produced no output ({desc}): "
                 f"{r.stderr.strip()[:160] or '(no stderr)'}")
            return None
        return json.loads(tmp.read_text())["jobs"][0]
    except Exception as e:
        warn(f"fio error ({desc}): {e}")
        return None
    finally:
        tmp.unlink(missing_ok=True)


def extract_metrics(job: dict, direction: str) -> Optional[dict]:
    """Pull bandwidth, IOPS, mean latency, and full percentile array."""
    try:
        jm = job[direction]
        clat = jm.get("clat_ns", {})
        pct  = clat.get("percentile", {}) or {}
        # Convert percentile array ns -> us, keep all stops fio reported
        clat_pct_us = {k: v / 1000 for k, v in pct.items()}
        return {
            "bw_mbs":      jm["bw"] / 1024,
            "iops":        jm["iops"],
            "lat_mean_us": jm["lat_ns"]["mean"] / 1000,
            "clat_pct_us": clat_pct_us,
        }
    except (KeyError, TypeError, ZeroDivisionError) as e:
        warn(f"could not parse '{direction}' metrics: {e}")
        return None


# =============================================================================
# TEST PLAN
# Expand (profile x mode sweep x durability x repeat) into a flat list of
# tests. lat_floor is pinned to jobs=1, qd=1. Pure function - no I/O.
# =============================================================================

@dataclass
class Test:
    profile:    Profile
    numjobs:    int
    iodepth:    int
    durability: str        # concrete: scratch or sync (never "both")
    directions: List[str]  # which result sides to record


def build_plan(cfg: Config) -> List[Test]:
    tests: List[Test] = []

    for prof in cfg.profiles:
        # lat_floor is a fixed single-point probe
        if prof.name == "lat_floor":
            job_list, depth_list = [1], [1]
        else:
            job_list, depth_list = cfg.mode.jobs, cfg.mode.iodepth

        # Resolve "both" into the concrete durability runs this profile needs
        if prof.durability == "both":
            dur_list = ["scratch", "sync"]
        else:
            dur_list = [prof.durability]

        # randrw yields both read and write; others yield one direction
        if prof.rw == "randrw":
            directions = ["read", "write"]
        elif "read" in prof.rw:
            directions = ["read"]
        else:
            directions = ["write"]

        for numjobs in job_list:
            for iodepth in depth_list:
                for dur in dur_list:
                    tests.append(Test(prof, numjobs, iodepth, dur, directions))

    return tests


def build_fio_params(test: Test) -> dict:
    """
    The per-test workload definition as a plain dict - the WHAT of a test.

    This is the inspectable surface: everything that defines the workload is
    here in one place, derived only from the Test (profile + sweep point).
    Environment-dependent params (filename, engine, direct, size, runtime,
    output) are NOT here - run_fio merges those in at execution time.

    Returns fio parameter names mapped to values (None = valueless flag).
    """
    params = {
        "rw":      test.profile.rw,
        "bs":      test.profile.block_size,
        "numjobs": test.numjobs,
        "iodepth": test.iodepth,
    }
    if test.durability == "sync":
        params["fdatasync"] = 1
    if test.profile.rwmixread is not None:
        params["rwmixread"] = test.profile.rwmixread
    return params


# =============================================================================
# RUN
# =============================================================================

def make_record(cfg: Config, t: Test, direction: str, run_number: int,
                fio_version: str, hostname: str,
                job: Optional[dict]) -> Record:
    """
    Build one finished Record from a test, its run context, and the fio result.

    Splitting this out keeps run_plan focused on loop structure. All the field
    mapping (test identity, environment, cache context, metrics) lives here in
    one place, so the schema and the loop don't tangle.
    """
    file_exceeds_ram = (parse_size_to_gb(cfg.file_size) >= 2 * cfg.mem_total_gb
                        if cfg.mem_total_gb > 0 else False)

    rec = Record(
        run_id=cfg.run_id,
        hostname=hostname,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        profile=t.profile.name,
        description=t.profile.description,
        rw=t.profile.rw,
        block_size=t.profile.block_size,
        durability=t.durability,
        numjobs=t.numjobs,
        iodepth=t.iodepth,
        direction=direction,
        run_number=run_number,
        fio_version=fio_version,
        engine=("psync" if t.iodepth == 1 else cfg.engine),
        direct=cfg.direct,
        runtime_s=cfg.mode.runtime,
        ramp_time_s=cfg.ramp_time,
        file_size=cfg.file_size,
        mem_total_gb=round(cfg.mem_total_gb, 1),
        file_exceeds_ram=file_exceeds_ram,
        caches_dropped=cfg.caches_dropped,
    )

    metrics = extract_metrics(job, direction) if job else None
    if metrics:
        rec.ok = True
        rec.bw_mbs      = round(metrics["bw_mbs"], 2)
        rec.iops        = round(metrics["iops"], 1)
        rec.lat_mean_us = round(metrics["lat_mean_us"], 1)
        rec.clat_pct_us = {k: round(v, 1) for k, v in metrics["clat_pct_us"].items()}
    else:
        rec.error = "fio failed or metrics unparseable"
    return rec


def run_plan(cfg: Config, plan: List[Test], fio_version: str) -> List[Record]:
    """
    Execute the test plan: for each test, run fio cfg.repeat times (dropping
    caches between runs) and turn each result into one Record per direction.
    """
    records: List[Record] = []
    hostname = socket.gethostname()
    total = len(plan)

    for idx, t in enumerate(plan, start=1):
        log(f"[{idx}/{total}] {t.profile.name} j{t.numjobs} qd{t.iodepth} {t.durability}")

        # Workload definition for this test - built once, reused across repeats.
        test_params = build_fio_params(t)

        for run_number in range(1, cfg.mode.repeat + 1):
            if cfg.mode.repeat > 1:
                log(f"    run {run_number}/{cfg.mode.repeat}")
            drop_caches()
            job = run_fio(cfg, test_params)

            for direction in t.directions:
                records.append(
                    make_record(cfg, t, direction, run_number,
                                fio_version, hostname, job))

    return records


# =============================================================================
# OUTPUT  (one JSON document - the only thing on stdout)
# =============================================================================

def emit(cfg: Config, fio_version: str, records: List[Record],
         elapsed: int) -> None:
    doc = {
        "schema_version": 1,
        "agent": "bench_agent.py",
        "run_id": cfg.run_id,
        "hostname": socket.gethostname(),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": cfg.mode.name,
        "target_dir": str(cfg.target_dir),
        "fio_version": fio_version,
        "engine": cfg.engine,
        "direct": cfg.direct,
        "elapsed_s": elapsed,
        "record_count": len(records),
        # Cache context for the whole run - quick validity check at a glance.
        "cache_context": {
            "mem_total_gb": round(cfg.mem_total_gb, 1),
            "file_size": cfg.file_size,
            "file_exceeds_ram": (parse_size_to_gb(cfg.file_size) >= 2 * cfg.mem_total_gb
                                 if cfg.mem_total_gb > 0 else False),
            "direct": cfg.direct,
            "caches_dropped": cfg.caches_dropped,
        },
        # Metadata block: blank for now, wrapper/orchestrator fills it later.
        "metadata": {
            "layer": "",
            "appliance_id": "",
            "config_version": "",
            "notes": "",
        },
        "records": [asdict(r) for r in records],
    }
    text = json.dumps(doc, indent=2)
    if cfg.output:
        cfg.output.write_text(text + "\n")
        log(f"wrote {len(records)} records -> {cfg.output}")
    else:
        print(text)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-host storage benchmark agent (emits JSON).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes (organized by intent, not just duration):
  quick      ~10 min  "does it work?"        - minimal points, 1 repeat
  operating  ~75 min  DEFAULT, "usable perf" - sweep to/just past the knee, 3 repeats
  limit      ~70 min  "where does it break?" - push into saturation, 2 repeats

Note: write profiles run twice (scratch + sync durability), which is most of
the runtime. Use --profiles to narrow, or --runtime to adjust per-test length.

Profiles: """ + ", ".join(PROFILES.keys()) + """

Examples:
  ./bench_agent.py -d /mnt/target --mode quick
  ./bench_agent.py -d /mnt/target --mode operating -o host1.json
  ./bench_agent.py -d /mnt/target --mode operating --runtime 120 -s 512g
  srun ... ./bench_agent.py -d /mnt/scratch --mode limit --run-id $SLURM_JOB_ID -o $SLURMD_NODENAME.json
        """)
    p.add_argument("-d", "--dir", required=True,
                   help="Target directory to benchmark")
    p.add_argument("--mode", default="operating", choices=list(MODES.keys()),
                   help="Intent: quick, operating (default), limit")
    p.add_argument("--runtime", type=int, default=None,
                   help="Override per-test runtime in seconds (any mode). "
                        "Use longer (120+) to defeat burst credits and smooth variance.")
    p.add_argument("--ramp-time", type=int, default=0,
                   help="Warm-up seconds before measurement starts (default 0). "
                        "fio runs this long first WITHOUT counting it, to exclude "
                        "cache warm-up from results. Useful on cached layers (GPFS "
                        "pagepool, NFS) where short runs mix warm-up with steady state.")
    p.add_argument("--profiles", default="all",
                   help="Comma-separated profile names, or 'all' (default)")
    p.add_argument("-s", "--size", default="4g",
                   help="Test file size per job (default: 4g). Should exceed "
                        "RAM/caches - the agent warns if it doesn't.")
    p.add_argument("--block-size", default=None,
                   help="Override the block size of ALL selected profiles "
                        "(e.g. 1m, 4m). Default: each profile's own size. "
                        "Useful for matching a filesystem's block size - e.g. "
                        "GPFS with a 4m block wants --block-size 4m, since the "
                        "default 4k random profiles hit it at its worst case. "
                        "Scope with --profiles. Passed straight to fio.")
    p.add_argument("--no-direct", action="store_true",
                   help="Disable O_DIRECT probe (default: try O_DIRECT)")
    p.add_argument("--run-id", default=None,
                   help="Shared run/job identifier (e.g. $SLURM_JOB_ID) for "
                        "correlating multi-node results. Default: timestamp.")
    p.add_argument("-o", "--output", default=None,
                   help="Write JSON to file (default: stdout)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the exact fio command for every test and exit "
                        "(runs nothing). Use to see what the agent would do.")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    if args.profiles == "all":
        profiles = list(PROFILES.values())
    else:
        profiles = []
        for name in (n.strip() for n in args.profiles.split(",")):
            if name not in PROFILES:
                die(f"Unknown profile '{name}'. Available: {', '.join(PROFILES)}")
            profiles.append(PROFILES[name])

    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")

    if args.ramp_time < 0:
        die("--ramp-time cannot be negative.")

    # --block-size overrides every selected profile's block size. Profile is
    # frozen, so rebuild each with the new size. Value passes straight to fio.
    if args.block_size:
        profiles = [replace(p, block_size=args.block_size) for p in profiles]

    # Mode is frozen; apply a --runtime override by building a copy.
    mode = MODES[args.mode]
    if args.runtime is not None:
        if args.runtime < 1:
            die("--runtime must be a positive number of seconds.")
        mode = replace(mode, runtime=args.runtime)

    return Config(
        target_dir = Path(args.dir),
        mode       = mode,
        profiles   = profiles,
        file_size  = args.size,
        use_direct = not args.no_direct,
        run_id     = run_id,
        output     = Path(args.output) if args.output else None,
        ramp_time  = args.ramp_time,
    )


def main() -> None:
    args = parse_args()
    cfg  = build_config(args)

    log(f"run_id={cfg.run_id} mode={cfg.mode.name} "
        f"profiles={[p.name for p in cfg.profiles]}")

    plan = build_plan(cfg)

    # Dry run: show the exact fio command for each test, run nothing.
    if args.dry_run:
        log(f"plan: {len(plan)} tests x {cfg.mode.repeat} repeat(s) - DRY RUN")
        cfg.engine = "io_uring"   # placeholder so engine selection is visible
        for t in plan:
            params = resolve_fio_params(cfg, build_fio_params(t),
                                        Path("<output.json>"))
            cmd = "fio " + " ".join(fio_params_to_args(params))
            print(f"# {t.profile.name}  ({t.durability}, dirs={t.directions})")
            print(cmd)
            print()
        return

    fio_version = setup(cfg)
    log(f"plan: {len(plan)} tests x {cfg.mode.repeat} repeat(s)")

    start = time.time()
    records = run_plan(cfg, plan, fio_version)
    elapsed = int(time.time() - start)

    emit(cfg, fio_version, records, elapsed)

    cfg.bench_target.unlink(missing_ok=True)
    ok = sum(1 for r in records if r.ok)
    log(f"done in {elapsed//60}m {elapsed%60}s - {ok}/{len(records)} records ok")


if __name__ == "__main__":
    main()
