"""Step 7: run steps 4 (and optionally 6) for many targets concurrently.

    python scripts/07_batch.py --ids 1431176943768690816 1865220153958197504
    python scripts/07_batch.py --id-file ids.txt --jobs 4 -- --map-only
    python scripts/07_batch.py --all --jackknife --cores 32

Each target is a separate subprocess of 04_fit_system.py (then, with
--jackknife, 06_sector_jackknife.py) with its own log in
results/logs/<id>_<step>.log. Everything after a bare `--` is passed on to the
child scripts (e.g. `-- --map-only --ld-law quad`).

CPU budget: --cores (default: all logical cores) is shared by the concurrent
jobs. --jobs targets run at once (default: min(number of targets,
cores // threads-per-job)); each child gets cores // (jobs x threads) processes
for its MAP Jacobian (--map-workers) and MCMC (--mcmc-procs), and
OMP/MKL/OPENBLAS_NUM_THREADS = --threads (default 1), so that
jobs x workers x threads <= cores. Your own --map-workers / --mcmc-procs after
`--` win over the budget.

Resumable: a step is skipped when its output (results/<id>/summary.json for
the fit, jackknife.json for the jackknife) exists and is newer than the code
(ebfit/*.py, config.py, the step scripts), unless --force. Every run is
appended to results/batch_status.csv. Failures do not stop the batch; Ctrl-C
terminates the children (and their worker processes) cleanly.
"""

import argparse
import csv
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

STEPS = {   # step name -> (script, output file that marks it as done)
    "fit": ("04_fit_system.py", "summary.json"),
    "jackknife": ("06_sector_jackknife.py", "jackknife.json"),
}
STATUS_FIELDS = ["id", "step", "start", "end", "exit_code", "wall_s", "status"]

_lock = threading.Lock()
_state = dict(running={}, done=0, failed=0, durations=[])   # for the progress display
_ui = dict(bar=None)    # the tqdm bar when active: messages then go through tqdm.write
_children = {}          # pid -> Popen, for the Ctrl-C clean-up
_stop = threading.Event()


def code_mtime():
    files = list((ROOT / "ebfit").glob("*.py")) + [ROOT / "config.py"]
    files += [ROOT / "scripts" / s for s, _ in STEPS.values()]
    return max(f.stat().st_mtime for f in files if f.exists())


def is_done(sid, step, code_t):
    f = config.RESULTS / str(sid) / STEPS[step][1]
    return f.exists() and f.stat().st_mtime > code_t


def kill_tree(proc):
    """Terminate a child and everything it spawned (the multiprocessing workers)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.kill()


def say(msg):
    if _ui["bar"] is not None:
        from tqdm import tqdm
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def last_progress(log_path, step):
    """Latest '[progress]' line of a child's log (its MAP round, systematics, MCMC step or
    jackknife group), without the tag."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 20000))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return "starting"
    for line in reversed(tail.replace("\r", "\n").splitlines()):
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


def log_status(row):
    path = config.RESULTS / "batch_status.csv"
    with _lock:
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, STATUS_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def run_step(sid, step, args, extra, env, per_job):
    """Run one step of one target; returns the status row."""
    script = ROOT / "scripts" / STEPS[step][0]
    cmd = [sys.executable, str(script), "--id", str(sid)]
    given = " ".join(extra)
    if "--map-workers" not in given:
        cmd += ["--map-workers", str(per_job)]
    if "--mcmc-procs" not in given:
        cmd += ["--mcmc-procs", str(per_job)]
    cmd += extra
    logdir = config.RESULTS / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log_path = logdir / f"{sid}_{step}.log"
    row = dict(id=sid, step=step, start=datetime.fromtimestamp(t0).isoformat(timespec="seconds"))
    if _stop.is_set():
        row.update(end=row["start"], exit_code="", wall_s=0, status="cancelled")
        return row
    with open(log_path, "w", buffering=1) as log:
        log.write("# " + " ".join(cmd) + "\n")
        kw = dict(start_new_session=True) if os.name != "nt" else {}
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, **kw)
        with _lock:
            _children[proc.pid] = proc
            _state["running"][sid] = (step, t0, log_path)
        try:
            rc = proc.wait()
        finally:
            with _lock:
                _children.pop(proc.pid, None)
                _state["running"].pop(sid, None)
    t1 = time.time()
    status = "ok" if rc == 0 else ("cancelled" if _stop.is_set() else "failed")
    row.update(end=datetime.fromtimestamp(t1).isoformat(timespec="seconds"), exit_code=rc,
               wall_s=round(t1 - t0, 1), status=status)
    log_status(row)
    say(f"[{datetime.now():%H:%M:%S}] {sid} {step}: {status} (exit {rc}, {t1 - t0:.0f} s)")
    return row


def run_target(sid, steps, args, extra, env, per_job, code_t):
    rows = []
    for step in steps:
        if _stop.is_set():
            break
        if not args.force and is_done(sid, step, code_t):
            rows.append(dict(id=sid, step=step, start="", end="", exit_code="", wall_s=0,
                             status="skipped (up to date)"))
            say(f"[{datetime.now():%H:%M:%S}] {sid} {step}: up to date, skipped")
            continue
        row = run_step(sid, step, args, extra, env, per_job)
        rows.append(row)
        if row["status"] != "ok":
            break           # no jackknife without a fit
    ran = [r for r in rows if r["status"] in ("ok", "failed", "cancelled")]
    with _lock:
        _state["done"] += 1
        _state["failed"] += any(r["status"] in ("failed", "cancelled") for r in rows)
        if ran and not _stop.is_set():
            _state["durations"].append(sum(r["wall_s"] for r in ran))
    return rows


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


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*", type=int, help="Gaia source ids")
    ap.add_argument("--id-file", help="text file, one source id per line (# comments allowed)")
    ap.add_argument("--all", action="store_true", help="every source_id in data/targets.csv")
    ap.add_argument("--jackknife", action="store_true",
                    help="run 06_sector_jackknife.py after each successful fit")
    ap.add_argument("--jobs", type=int, default=None,
                    help="targets run at once (default: min(targets, cores // threads))")
    ap.add_argument("--cores", type=int, default=os.cpu_count() or 1,
                    help="CPU budget shared by all jobs (default: all logical cores)")
    ap.add_argument("--threads", type=int, default=1,
                    help="BLAS/OpenMP threads per child process (default 1)")
    ap.add_argument("--force", action="store_true", help="rerun even if the results are up to date")
    ap.add_argument("--no-progress", action="store_true",
                    help="plain log lines instead of the live tqdm display (default on a terminal)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return ap


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    args = make_parser().parse_args(argv)
    ids = read_ids(args)
    if not ids:
        sys.exit("no targets: give --ids, --id-file or --all")
    steps = ["fit"] + (["jackknife"] if args.jackknife else [])
    code_t = code_mtime()
    todo = [s for s in ids if args.force or any(not is_done(s, st, code_t) for st in steps)]
    jobs = args.jobs or max(1, args.cores // max(1, args.threads))
    jobs = max(1, min(jobs, len(todo) or 1))
    per_job = max(1, args.cores // (jobs * max(1, args.threads)))
    env = dict(os.environ, PYTHONUNBUFFERED="1")     # so the logs (and the progress display) are live
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = str(args.threads)
    print(f"{len(ids)} targets ({len(ids) - len(todo)} up to date), steps {'+'.join(steps)}; "
          f"{jobs} concurrent jobs x {per_job} worker processes x {args.threads} BLAS threads "
          f"(budget {args.cores} cores)", flush=True)
    if args.dry_run:
        for s in todo:
            print("  would run", s)
        return
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    results, t_start = [], time.time()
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
    futs = [ex.submit(run_target, s, steps, args, extra, env, per_job, code_t) for s in ids]
    try:
        for f in futs:
            results += f.result()
    except KeyboardInterrupt:
        print("\nInterrupted: terminating children ...", flush=True)
        _stop.set()
        for f in futs:
            f.cancel()
        with _lock:
            procs = list(_children.values())
        for p in procs:
            kill_tree(p)
        ex.shutdown(wait=True)
        results = [r for f in futs if f.done() and not f.cancelled() for r in f.result()]
    else:
        ex.shutdown()
    finally:
        if mon is not None:
            mon_stop.set()
            mon.join()
            _ui["bar"] = None
            for b in reversed(bars):
                b.close()

    print(f"\n{'id':>20s} {'step':10s} {'status':22s} {'exit':>5s} {'wall [s]':>9s}")
    for r in results:
        print(f"{r['id']:>20} {r['step']:10s} {r['status']:22s} {str(r['exit_code']):>5s} "
              f"{r['wall_s']:>9}")
    bad = [r for r in results if r["status"] in ("failed", "cancelled")]
    print(f"\n{len(results) - len(bad)} ok/skipped, {len(bad)} failed or cancelled, "
          f"total wall time {time.time() - t_start:.0f} s; logs in {config.RESULTS / 'logs'}, "
          f"status in {config.RESULTS / 'batch_status.csv'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
