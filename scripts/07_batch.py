"""Step 7: run steps 4 (and optionally 6) for many targets concurrently.

    python scripts/07_batch.py --ids 1431176943768690816 1865220153958197504
    python scripts/07_batch.py --id-file ids.txt --jobs 4 --fit-args "--map-only"
    python scripts/07_batch.py --all --jackknife --jk-args "--groups 5" -- --ld-law quad

Each target is a separate subprocess of 04_fit_system.py (then, with
--jackknife, 06_sector_jackknife.py) with its own log in
results/logs/<id>_<step>.log (appended to, each run under a timestamped
header). Options for the children:

  --fit-args "..."   passed to 04 AND 06 (06 rebuilds the same fit: --ld-law,
                     --fit-l3, --map-only, --require-gaia-l3, ...); anything
                     after a bare `--` is added to these
  --jk-args "..."    passed to 06 only (--groups, --per-group, --no-gaia-phot)

CPU budget: --cores (default: floor(0.85 x logical cores), 30 of 36, so the
machine stays usable) is shared by the concurrent jobs. --jobs targets run at
once (default: min(targets, cores // threads), and no more than the memory
allows: about 0.5 GB per fit plus 0.3 GB per MAP worker, of 85% of the
RAM). Each child gets cores // (jobs x threads) as the CAP on its automatic
MAP Jacobian workers (--map-workers-max: small fits stay serial) and on its
MCMC processes (--mcmc-procs), and OMP/MKL/OPENBLAS_NUM_THREADS = --threads
(default 1). Your own --map-workers / --map-workers-max / --mcmc-procs in
--fit-args win.

Resumable: after a step exits 0 a stamp results/<id>/.done_<step>.json is
written (the step, its arguments and the code version: git HEAD, dirty flag
and the newest mtime of ebfit/, scripts/ and config.py). A step is skipped
when its output exists and its stamp matches the step and arguments and is
newer than the code (a jackknife stamp must also be newer than the fit's);
--force reruns everything. On Windows the system is kept from sleeping while
the batch runs (not the display; --allow-sleep to opt out). --timeout kills a step after that many seconds
(status "timeout"). Failures do not stop the batch; Ctrl-C stops starting new
work, kills the children with their worker processes and marks them
"cancelled". results/batch_status.csv gets one row per target and run
(skipped and cancelled ones included). A lock file (results/.batch.lock)
keeps two batch runners from working on the same results at once.
"""

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from ebfit.fit import MAP_WORKERS_MAX, cpu_budget  # noqa: E402

STEPS = {   # step name -> (script, output file that marks it as done)
    "fit": ("04_fit_system.py", "summary.json"),
    "jackknife": ("06_sector_jackknife.py", "jackknife.json"),
}
JK_ONLY_OPTIONS = ("--groups", "--per-group", "--no-gaia-phot")   # 06's own flags
WORKER_OPTIONS = ("--map-workers", "--map-workers-max", "--mcmc-procs")   # don't change results
STATUS_FIELDS = ["run_start", "id", "status", "fit", "fit_exit", "fit_wall_s", "jackknife",
                 "jackknife_exit", "jackknife_wall_s", "start", "end", "wall_s"]
GB_PER_FIT, GB_PER_WORKER, RAM_FRACTION = 0.5, 0.3, 0.85
LOG_HEADER = "===== "       # starts the header line of each run in a log
POLL_S = 0.5

_lock = threading.Lock()
_state = dict(running={}, done=0, failed=0, durations=[])   # for the progress display
_ui = dict(bar=None)    # the tqdm bar when active: messages then go through tqdm.write
_children = {}          # pid -> Popen, for the Ctrl-C clean-up
_stop = threading.Event()


def results_dir():
    return Path(config.RESULTS)


# ----------------------------------------------------------------- code version / stamps
def code_files():
    files = list((ROOT / "ebfit").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    return files + [ROOT / "config.py"]


def code_version():
    """dict(git_head, git_dirty, code_mtime): the code a result was made with.
    git fields are None outside a git checkout (or without git)."""
    head = dirty = None
    try:
        kw = dict(cwd=ROOT, capture_output=True, text=True, timeout=20, **_no_window())
        r = subprocess.run(["git", "rev-parse", "HEAD"], **kw)
        if r.returncode == 0:
            head = r.stdout.strip()
            st = subprocess.run(["git", "status", "--porcelain", "--", "ebfit", "scripts",
                                 "config.py"], **kw)
            dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    mt = max((f.stat().st_mtime for f in code_files() if f.exists()), default=0.0)
    return dict(git_head=head, git_dirty=dirty, code_mtime=mt)


def stamp_path(sid, step):
    return results_dir() / str(sid) / f".done_{step}.json"


def write_stamp(sid, step, args, code):
    """Record a successful step (atomically)."""
    p = stamp_path(sid, step)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(step=step, args=list(args), code=code, time=time.time(),
                                   finished=datetime.now().isoformat(timespec="seconds")),
                              indent=1))
    os.replace(tmp, p)


def read_stamp(sid, step):
    try:
        return json.loads(stamp_path(sid, step).read_text())
    except (OSError, ValueError):
        return None


def is_done(sid, step, args, code):
    """True if step's output exists and its stamp matches the step, the
    arguments and the code (same git HEAD; written after the newest code
    change); a jackknife must also be newer than the fit."""
    out = results_dir() / str(sid) / STEPS[step][1]
    st = read_stamp(sid, step)
    if not out.exists() or st is None:
        return False
    if st.get("step") != step or list(st.get("args", [])) != list(args):
        return False
    c = st.get("code") or {}
    if code.get("git_head") is not None and c.get("git_head") != code["git_head"]:
        return False
    if not st.get("time", 0) > code["code_mtime"]:
        return False
    if step == "jackknife":
        fit = read_stamp(sid, "fit")
        if fit is None or not st["time"] > fit.get("time", float("inf")):
            return False
    return True


# ----------------------------------------------------------------- processes
def _no_window():
    """Popen keywords: no console window on Windows."""
    if os.name == "nt":
        return dict(creationflags=subprocess.CREATE_NO_WINDOW)
    return {}


def child_popen_kwargs():
    """Windows: own process group (the console's Ctrl-C goes to us, not the
    children) and no console window; POSIX: own session (killpg)."""
    if os.name == "nt":
        return dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
    return dict(start_new_session=True)


def kill_tree(proc):
    """Terminate a child and everything it spawned (the multiprocessing workers)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_no_window())
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def pid_alive(pid):
    """Is process pid running? (Never signals it: os.kill would terminate it on Windows.)"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))    # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259     # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(on):
    """Windows: keep the system from sleeping while the batch runs (not the
    display); on=False restores the default. A no-op elsewhere. Returns
    whether the call was made and succeeded."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except (OSError, AttributeError):
        return False


class BatchLock:
    """results/.batch.lock with our pid; a lock of a dead process is taken over."""

    def __init__(self, path):
        self.path, self.held = Path(path), False

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(json.loads(self.path.read_text()).get("pid", -1))
                except (OSError, ValueError):
                    pid = -1
                if pid_alive(pid):
                    return False, pid
                try:
                    self.path.unlink()            # stale: its runner is gone
                except OSError:
                    pass
                continue
            with os.fdopen(fd, "w") as fh:
                json.dump(dict(pid=os.getpid(), started=datetime.now().isoformat(timespec="seconds")),
                          fh)
            self.held = True
            return True, os.getpid()
        return False, -1

    def release(self):
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.held = False


# ----------------------------------------------------------------- display
def say(msg):
    if _ui["bar"] is not None:
        from tqdm import tqdm
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def last_progress(log_path, step):
    """Latest '[progress]' line of the current run in a child's log (its MAP round,
    systematics, MCMC step or jackknife group), without the tag."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 20000))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return "starting"
    for line in reversed(tail.replace("\r", "\n").splitlines()):
        if line.startswith(LOG_HEADER):
            break                               # earlier runs don't count
        if line.startswith("[progress]"):
            return line[len("[progress]"):].strip()
    return "setting up the fit" if step == "fit" else "setting up"


def fmt_t(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def monitor(bar, slots, total, stop):
    """Redraw the overall bar and one line per running target every 2 s."""
    while not stop.wait(2.0):
        with _lock:
            running = dict(_state["running"])
            done, failed, dur = _state["done"], _state["failed"], list(_state["durations"])
        bar.n = done
        left = total - done
        eta = "?"
        if dur:
            avg = sum(dur[-8:]) / len(dur[-8:])       # moving average of per-target wall time
            eta = fmt_t(avg * left / max(1, len(slots)))
        bar.set_postfix_str(f"running {len(running)}, failed {failed}, ETA {eta}", refresh=False)
        bar.refresh()
        now = time.time()
        items = sorted(running.items())
        for k, slot in enumerate(slots):
            if k < len(items):
                sid, (step, t0, lp) = items[k]
                slot.set_description_str(f"  {sid} {step:9s} {fmt_t(now - t0):>7s}  {last_progress(lp, step)}"[:110])
            else:
                slot.set_description_str("")
            slot.refresh()


# ----------------------------------------------------------------- status CSV
def status_path():
    return results_dir() / "batch_status.csv"


def log_status(row):
    """Append one row (one target of one run) to batch_status.csv; a file with an
    older header is moved aside first."""
    path = status_path()
    with _lock:
        if path.exists():
            with open(path, newline="") as fh:
                head = next(csv.reader(fh), [])
            if head != STATUS_FIELDS:
                path.rename(path.with_name(f"batch_status_old_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, STATUS_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in STATUS_FIELDS})


def target_row(sid, steps, results, run_start):
    """One CSV row for a target from its per-step results."""
    row = dict(run_start=run_start, id=sid)
    for st in STEPS:
        r = results.get(st)
        if st not in steps:
            row[st] = "not requested"
            continue
        row[st] = r["status"] if r else "cancelled"
        if r:
            row[f"{st}_exit"], row[f"{st}_wall_s"] = r.get("exit_code", ""), r.get("wall_s", 0)
    stats = [row[s] for s in steps]
    for bad in ("cancelled", "timeout", "failed"):
        if bad in stats:
            row["status"] = bad
            break
    else:
        row["status"] = "skipped" if all(s.startswith("skipped") for s in stats) else "ok"
    t = [r for r in results.values() if r and r.get("start")]
    row["start"] = min(r["start"] for r in t) if t else ""
    row["end"] = max(r["end"] for r in t) if t else ""
    row["wall_s"] = round(sum(float(r.get("wall_s") or 0) for r in results.values() if r), 1)
    return row


# ----------------------------------------------------------------- running
def step_args(step, fit_args, jk_args):
    """The result-relevant arguments of a step (worker counts left out)."""
    a = list(fit_args) + (list(jk_args) if step == "jackknife" else [])
    out, skip = [], False
    for x in a:
        if skip:
            skip = False
            continue
        name = x.split("=", 1)[0]
        if name in WORKER_OPTIONS:
            skip = "=" not in x
            continue
        out.append(x)
    return out


def build_cmd(sid, step, fit_args, jk_args, per_job):
    """Command line of one step of one target."""
    cmd = [sys.executable, str(ROOT / "scripts" / STEPS[step][0]), "--id", str(sid)]
    given = {x.split("=", 1)[0] for x in fit_args}
    if not given & {"--map-workers", "--map-workers-max"}:
        cmd += ["--map-workers-max", str(per_job)]     # a cap: small fits stay serial
    if "--mcmc-procs" not in given:
        cmd += ["--mcmc-procs", str(per_job)]
    cmd += list(fit_args)
    if step == "jackknife":
        cmd += list(jk_args)
    return cmd


def run_step(sid, step, opts, env, per_job, code):
    """Run one step of one target; returns the step's result dict."""
    cmd = build_cmd(sid, step, opts.fit_args, opts.jk_args, per_job)
    logdir = results_dir() / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{sid}_{step}.log"
    t0 = time.time()
    row = dict(step=step, start=datetime.fromtimestamp(t0).isoformat(timespec="seconds"))
    with open(log_path, "a", buffering=1) as log:
        log.write(f"\n{LOG_HEADER}{datetime.now().isoformat(timespec='seconds')} "
                  f"{' '.join(cmd)}\n")
        with _lock:   # the stop flag and the child registry change together (see main)
            if _stop.is_set():
                row.update(end=row["start"], exit_code="", wall_s=0, status="cancelled")
                log.write("(cancelled before start)\n")
                return row
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                                    **child_popen_kwargs())
            _children[proc.pid] = proc
            _state["running"][sid] = (step, t0, log_path)
        timed_out = False
        try:
            while True:
                try:
                    rc = proc.wait(timeout=POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    if opts.timeout and time.time() - t0 > opts.timeout:
                        timed_out = True
                        kill_tree(proc)
                        rc = proc.wait()
                        break
                    if _stop.is_set():
                        kill_tree(proc)
                        rc = proc.wait()
                        break
        finally:
            with _lock:
                _children.pop(proc.pid, None)
                _state["running"].pop(sid, None)
        if timed_out:
            log.write(f"\n(killed by 07_batch.py: --timeout {opts.timeout:g} s)\n")
    t1 = time.time()
    status = ("timeout" if timed_out else "ok" if rc == 0
              else "cancelled" if _stop.is_set() else "failed")
    if status == "ok":
        write_stamp(sid, step, step_args(step, opts.fit_args, opts.jk_args), code)
    row.update(end=datetime.fromtimestamp(t1).isoformat(timespec="seconds"), exit_code=rc,
               wall_s=round(t1 - t0, 1), status=status)
    say(f"[{datetime.now():%H:%M:%S}] {sid} {step}: {status} (exit {rc}, {t1 - t0:.0f} s)")
    return row


def run_target(sid, steps, opts, env, per_job, code, run_start):
    """All steps of one target; logs its CSV row; returns (sid, {step: result})."""
    results = {}
    for step in steps:
        if _stop.is_set():
            break
        if not opts.force and is_done(sid, step, step_args(step, opts.fit_args, opts.jk_args), code):
            results[step] = dict(step=step, status="skipped (up to date)", exit_code="", wall_s=0)
            say(f"[{datetime.now():%H:%M:%S}] {sid} {step}: up to date, skipped")
            continue
        results[step] = run_step(sid, step, opts, env, per_job, code)
        if results[step]["status"] != "ok":
            break           # no jackknife without a fit
    for step in steps:      # steps not reached
        if step not in results:
            prev = [r["status"] for r in results.values()]
            results[step] = dict(step=step, exit_code="", wall_s=0,
                                 status="cancelled" if _stop.is_set() else
                                 "not run (" + (prev[-1] if prev else "?") + ")")
    log_status(target_row(sid, steps, results, run_start))
    ran = [r for r in results.values() if r["status"] in ("ok", "failed", "timeout")]
    with _lock:
        _state["done"] += 1
        _state["failed"] += any(r["status"] in ("failed", "timeout", "cancelled")
                                for r in results.values())
        if ran and not _stop.is_set():
            _state["durations"].append(sum(r["wall_s"] for r in ran))
    return sid, results


def read_ids(args):
    ids = [int(x) for x in args.ids or []]
    if args.id_file:
        for line in Path(args.id_file).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                ids.append(int(line))
    if args.all:
        import pandas as pd
        ids += [int(x) for x in pd.read_csv(config.DATA / "targets.csv")["source_id"]]
    return list(dict.fromkeys(ids))


def total_ram_gb():
    """Physical memory [GB], or None if unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys / 2**30
            return None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError):
        return None


def plan_jobs(n_targets, cores, threads, jobs=None, ram_gb=None):
    """(jobs, workers per job, why): jobs = --jobs or min(targets, cores // threads),
    lowered (unless --jobs was given) until jobs x (GB_PER_FIT + GB_PER_WORKER x
    min(workers, MAP_WORKERS_MAX)) fits in RAM_FRACTION of the RAM;
    workers = cores // (jobs x threads)."""
    threads = max(1, threads)
    j = jobs or max(1, cores // threads)
    j = max(1, min(j, n_targets or 1))
    why = "cores"
    per = lambda j: max(1, cores // (j * threads))   # noqa: E731
    need = lambda j: j * (GB_PER_FIT + GB_PER_WORKER * min(per(j), MAP_WORKERS_MAX))  # noqa: E731
    if not jobs and ram_gb:
        while j > 1 and need(j) > RAM_FRACTION * ram_gb:
            j -= 1
            why = f"memory ({ram_gb:.0f} GB)"
    return j, per(j), why


def split_passthrough(argv):
    """(own argv, fit args, jk args): --fit-args / --jk-args (each a quoted
    string, given as `--fit-args "..."` or `--fit-args=...`, repeatable) and
    everything after a bare `--` (fit args) are taken out before parsing, so
    values that start with '-' are not mistaken for our options."""
    own, fit_a, jk_a = [], [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            fit_a += argv[i + 1:]
            break
        for flag, dest in (("--fit-args", fit_a), ("--jk-args", jk_a)):
            if a == flag:
                if i + 1 >= len(argv):
                    sys.exit(f"{flag} needs a value")
                dest += shlex.split(argv[i + 1])
                i += 2
                break
            if a.startswith(flag + "="):
                dest += shlex.split(a[len(flag) + 1:])
                i += 1
                break
        else:
            own.append(a)
            i += 1
    return own, fit_a, jk_a


def check_passthrough(fit_args, jk_args):
    """Reject options in the wrong place (06-only flags in the fit args, --id)."""
    names = {x.split("=", 1)[0] for x in fit_args}
    wrong = sorted(names & set(JK_ONLY_OPTIONS))
    if wrong:
        sys.exit(f"{', '.join(wrong)} belong(s) to 06_sector_jackknife.py only: pass via --jk-args")
    if "--id" in names or "--id" in {x.split("=", 1)[0] for x in jk_args}:
        sys.exit("--id is set per target by the batch runner: give --ids / --id-file / --all")


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*", type=int, help="Gaia source ids")
    ap.add_argument("--id-file", help="text file, one source id per line (# comments allowed)")
    ap.add_argument("--all", action="store_true", help="every source_id in data/targets.csv")
    ap.add_argument("--jackknife", action="store_true",
                    help="run 06_sector_jackknife.py after each successful fit")
    ap.add_argument("--fit-args", metavar='"ARGS"',
                    help="options for 04_fit_system.py (also given to 06, which rebuilds the fit); "
                         "also: anything after a bare --")
    ap.add_argument("--jk-args", metavar='"ARGS"',
                    help="options for 06_sector_jackknife.py only (e.g. \"--groups 5\")")
    ap.add_argument("--jobs", type=int, default=None,
                    help="targets run at once (default: min(targets, cores // threads), lowered to "
                         f"fit {100 * RAM_FRACTION:.0f}%% of the RAM at ~{GB_PER_FIT} GB per fit + "
                         f"{GB_PER_WORKER} GB per MAP worker)")
    ap.add_argument("--cores", type=int, default=cpu_budget(),
                    help="CPU budget shared by all jobs (default: floor(0.85 x logical cores) = "
                         f"{cpu_budget()} here, so the machine stays usable)")
    ap.add_argument("--threads", type=int, default=1,
                    help="BLAS/OpenMP threads per child process (default 1)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds per step; a step running longer is killed (status 'timeout')")
    ap.add_argument("--force", action="store_true", help="rerun even if the results are up to date")
    ap.add_argument("--no-progress", action="store_true",
                    help="plain log lines instead of the live tqdm display (default on a terminal)")
    ap.add_argument("--allow-sleep", action="store_true",
                    help="let Windows sleep during the batch (default: system sleep is blocked "
                         "while it runs; the display may still turn off)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return ap


def main(argv=None):
    own, fit_a, jk_a = split_passthrough(sys.argv[1:] if argv is None else argv)
    args = make_parser().parse_args(own)
    args.fit_args, args.jk_args = fit_a, jk_a
    check_passthrough(args.fit_args, args.jk_args)
    ids = read_ids(args)
    if not ids:
        sys.exit("no targets: give --ids, --id-file or --all")
    steps = ["fit"] + (["jackknife"] if args.jackknife else [])
    code = code_version()
    todo = [s for s in ids if args.force or any(
        not is_done(s, st, step_args(st, args.fit_args, args.jk_args), code) for st in steps)]
    jobs, per_job, why = plan_jobs(len(todo), args.cores, args.threads, args.jobs, total_ram_gb())
    env = dict(os.environ, PYTHONUNBUFFERED="1")     # so the logs (and the progress display) are live
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = str(args.threads)
    print(f"{len(ids)} targets ({len(ids) - len(todo)} up to date), steps {'+'.join(steps)}; "
          f"{jobs} concurrent jobs (limited by {why}) x up to {per_job} worker processes x "
          f"{args.threads} BLAS threads (budget {args.cores} of {os.cpu_count()} cores)", flush=True)
    print(f"  fit args: {' '.join(args.fit_args) or '(none)'}"
          + (f"; jackknife args: {' '.join(args.jk_args) or '(none)'}" if args.jackknife else ""),
          flush=True)
    if args.dry_run:
        for s in todo:
            print("  would run", " ; ".join(" ".join(build_cmd(s, st, args.fit_args, args.jk_args,
                                                                 per_job)[1:]) for st in steps))
        return 0
    results_dir().mkdir(parents=True, exist_ok=True)
    lock = BatchLock(results_dir() / ".batch.lock")
    ok, pid = lock.acquire()
    if not ok:
        sys.exit(f"another 07_batch.py (pid {pid}) is running on {results_dir()} "
                 f"(lock file {lock.path}); wait for it or remove the lock if that is wrong")
    run_start = datetime.now().isoformat(timespec="seconds")
    awake = False
    try:
        if not args.allow_sleep:
            awake = keep_awake(True)
        return _run(ids, steps, args, env, jobs, per_job, code, run_start)
    finally:
        if awake:
            keep_awake(False)
        lock.release()


def _run(ids, steps, args, env, jobs, per_job, code, run_start):
    out, t_start = {}, time.time()
    ex = ThreadPoolExecutor(max_workers=jobs)
    live = not args.no_progress and sys.stdout.isatty()
    mon_stop, mon, bars = threading.Event(), None, []
    if live:
        from tqdm import tqdm
        total = len(ids)
        bar = tqdm(total=total, position=0, leave=True, dynamic_ncols=True, ascii=True,
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}] {postfix}", desc="targets")
        slots = [tqdm(total=0, position=k + 1, leave=False, bar_format="{desc}", desc="")
                 for k in range(jobs)]
        bars = [bar] + slots
        _ui["bar"] = bar
        mon = threading.Thread(target=monitor, args=(bar, slots, total, mon_stop), daemon=True)
        mon.start()
    futs = {ex.submit(run_target, s, steps, args, env, per_job, code, run_start): s for s in ids}
    interrupted = False
    try:
        pending = list(futs)
        while pending:          # short waits: Ctrl-C is seen within POLL_S
            f = pending[0]
            try:
                sid, res = f.result(timeout=POLL_S)
            except FutTimeout:
                continue
            out[sid] = res
            pending.pop(0)
        ex.shutdown()
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted: stopping, killing the running children ...", flush=True)
        with _lock:            # from here no step can start (run_step checks under the lock)
            _stop.set()
            procs = list(_children.values())
        for f in futs:
            f.cancel()
        for p in procs:
            kill_tree(p)
        ex.shutdown(wait=True)
        for f, sid in futs.items():
            if f.cancelled():   # never started: still one row per target
                res = {st: dict(step=st, status="cancelled", exit_code="", wall_s=0) for st in steps}
                log_status(target_row(sid, steps, res, run_start))
                out[sid] = res
            elif f.done() and f.exception() is None:
                out[sid] = f.result()[1]
    finally:
        if mon is not None:
            mon_stop.set()
            mon.join()
            _ui["bar"] = None
            for b in reversed(bars):
                b.close()

    print(f"\n{'id':>20s} {'step':10s} {'status':26s} {'exit':>5s} {'wall [s]':>9s}")
    bad = 0
    for sid in ids:
        res = out.get(sid, {})
        for st in steps:
            r = res.get(st, dict(status="cancelled", exit_code="", wall_s=0))
            bad += r["status"] in ("failed", "timeout", "cancelled")
            print(f"{sid:>20} {st:10s} {r['status']:26s} {str(r['exit_code']):>5s} {r['wall_s']:>9}")
    print(f"\n{len(ids)} targets, {bad} step(s) failed, timed out or cancelled, total wall time "
          f"{time.time() - t_start:.0f} s; logs in {results_dir() / 'logs'}, status in "
          f"{status_path()}")
    return 130 if interrupted else (1 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
