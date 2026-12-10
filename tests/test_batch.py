"""scripts/07_batch.py: CPU / memory budget, argument passthrough, resume
stamps, timeouts, Ctrl-C (stop flag), status CSV, lock file and logs."""

import csv
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from ebfit import fit  # noqa: E402


@pytest.fixture
def batch(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("batch07", ROOT / "scripts" / "07_batch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    return mod


def _opts(**kw):
    d = dict(fit_args=[], jk_args=[], timeout=None, force=False)
    d.update(kw)
    return SimpleNamespace(**d)


def _sleeper(seconds, code=0):
    return [sys.executable, "-c", f"import time, sys; time.sleep({seconds}); sys.exit({code})"]


def test_default_cores_is_85_percent_of_logical_cores(batch):
    n = os.cpu_count() or 1
    assert batch.make_parser().parse_args([]).cores == max(1, int(0.85 * n))
    assert fit.cpu_budget(36) == 30 and fit.cpu_budget(1) == 1 and fit.cpu_budget(8) == 6
    assert "0.85" in batch.make_parser().format_help()


def test_auto_workers_capped_by_cpu_budget(monkeypatch):
    f = SimpleNamespace(phot=[SimpleNamespace(t=range(10**6))], map_workers_max=None)
    monkeypatch.setattr(fit.os, "cpu_count", lambda: 36)
    assert fit.EBFitter.auto_map_workers(f, 40) == 16                 # MAP_WORKERS_MAX
    monkeypatch.setattr(fit.os, "cpu_count", lambda: 12)
    assert fit.EBFitter.auto_map_workers(f, 40) == 10                 # floor(0.85 x 12)
    f.map_workers_max = 3                                              # the batch's cap (A2)
    assert fit.EBFitter.auto_map_workers(f, 40) == 3
    small = SimpleNamespace(phot=[SimpleNamespace(t=range(100))], map_workers_max=3)
    assert fit.EBFitter.auto_map_workers(small, 40) == 1               # small fits stay serial


def test_passthrough_and_groups_only_to_jackknife(batch):
    own, fa, ja = batch.split_passthrough(
        ["--ids", "1", "--fit-args", "--map-only --ld-law quad", "--jk-args=--groups 5",
         "--jackknife", "--", "--no-systematics"])
    assert own == ["--ids", "1", "--jackknife"]
    assert fa == ["--map-only", "--ld-law", "quad", "--no-systematics"] and ja == ["--groups", "5"]
    fit_cmd = batch.build_cmd(1, "fit", fa, ja, 4)
    jk_cmd = batch.build_cmd(1, "jackknife", fa, ja, 4)
    assert "--groups" not in fit_cmd and jk_cmd[-2:] == ["--groups", "5"]
    assert "--map-only" in jk_cmd                                      # 06 rebuilds the same fit
    # A2: a cap, not a forced worker count; the user's own value wins
    assert "--map-workers-max" in fit_cmd and "--map-workers" not in fit_cmd
    cmd = batch.build_cmd(1, "fit", ["--map-workers", "2"], [], 4)
    assert "--map-workers-max" not in cmd and cmd.count("--map-workers") == 1
    with pytest.raises(SystemExit):
        batch.check_passthrough(["--groups", "3"], [])
    with pytest.raises(SystemExit):
        batch.check_passthrough(["--id", "3"], [])
    assert batch.step_args("fit", ["--map-workers", "3", "--map-only", "--mcmc-procs=2"], []) == \
        ["--map-only"]


def test_resume_stamps(batch, tmp_path):
    code = dict(git_head="abc", git_dirty=False, code_mtime=time.time() - 100)
    out = config.RESULTS / "7"
    out.mkdir(parents=True)
    assert not batch.is_done(7, "fit", [], code)                       # nothing there
    (out / "summary.json").write_text("{}")
    assert not batch.is_done(7, "fit", [], code)                       # output but no stamp
    batch.write_stamp(7, "fit", ["--map-only"], code)
    assert batch.is_done(7, "fit", ["--map-only"], code)
    assert not batch.is_done(7, "fit", [], code)                       # other arguments
    assert not batch.is_done(7, "fit", ["--map-only"], dict(code, git_head="def"))
    assert not batch.is_done(7, "fit", ["--map-only"], dict(code, code_mtime=time.time() + 5))
    # jackknife: must be newer than the fit
    (out / "jackknife.json").write_text("{}")
    batch.write_stamp(7, "jackknife", ["--map-only"], code)
    assert batch.is_done(7, "jackknife", ["--map-only"], code)
    st = json.loads(batch.stamp_path(7, "jackknife").read_text())
    st["time"] = json.loads(batch.stamp_path(7, "fit").read_text())["time"] - 1
    batch.stamp_path(7, "jackknife").write_text(json.dumps(st))
    assert not batch.is_done(7, "jackknife", ["--map-only"], code)
    v = batch.code_version()
    assert v["code_mtime"] > 0 and "git_head" in v


def test_run_step_ok_failed_timeout_and_stamp(batch, monkeypatch):
    code = dict(git_head=None, git_dirty=None, code_mtime=0.0)
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(0, 0))
    r = batch.run_step(5, "fit", _opts(), dict(os.environ), 1, code)
    assert r["status"] == "ok" and batch.read_stamp(5, "fit")["args"] == []
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(0, 3))
    assert batch.run_step(6, "fit", _opts(), dict(os.environ), 1, code)["status"] == "failed"
    assert batch.read_stamp(6, "fit") is None
    # A5: --timeout kills the tree
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(60))
    t0 = time.time()
    r = batch.run_step(8, "fit", _opts(timeout=1.0), dict(os.environ), 1, code)
    assert r["status"] == "timeout" and time.time() - t0 < 20
    # A8: logs are appended under a timestamped header per run
    log = (config.RESULTS / "logs" / "8_fit.log").read_text()
    batch.run_step(8, "fit", _opts(timeout=0.5), dict(os.environ), 1, code)
    log2 = (config.RESULTS / "logs" / "8_fit.log").read_text()
    assert log2.startswith(log) and log2.count(batch.LOG_HEADER) == 2 and "--timeout" in log2


def test_stop_flag_cancels_running_and_new_steps(batch, monkeypatch):
    """A1: after the stop flag no step starts, and a running child is killed
    and reported as cancelled (not failed)."""
    code = dict(git_head=None, git_dirty=None, code_mtime=0.0)
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(60))
    threading.Timer(1.0, batch._stop.set).start()
    t0 = time.time()
    r = batch.run_step(9, "fit", _opts(), dict(os.environ), 1, code)
    assert r["status"] == "cancelled" and time.time() - t0 < 20 and not batch._children
    r = batch.run_step(10, "fit", _opts(), dict(os.environ), 1, code)      # never started
    assert r["status"] == "cancelled" and r["exit_code"] == ""
    sid, res = batch.run_target(11, ["fit", "jackknife"], _opts(), dict(os.environ), 1, code, "t")
    assert {v["status"] for v in res.values()} == {"cancelled"}
    if os.name == "nt":
        import subprocess
        fl = batch.child_popen_kwargs()["creationflags"]
        assert fl & subprocess.CREATE_NO_WINDOW and fl & subprocess.CREATE_NEW_PROCESS_GROUP


def test_status_csv_one_row_per_target(batch, monkeypatch):
    code = dict(git_head=None, git_dirty=None, code_mtime=0.0)
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(0, 0))
    batch.run_target(1, ["fit", "jackknife"], _opts(), dict(os.environ), 1, code, "run1")
    (config.RESULTS / "1" / "summary.json").write_text("{}")
    (config.RESULTS / "1" / "jackknife.json").write_text("{}")
    batch.run_target(1, ["fit", "jackknife"], _opts(), dict(os.environ), 1, code, "run2")  # skipped
    monkeypatch.setattr(batch, "build_cmd", lambda *a: _sleeper(0, 1))
    batch.run_target(2, ["fit", "jackknife"], _opts(), dict(os.environ), 1, code, "run2")
    rows = list(csv.DictReader(open(batch.status_path(), newline="")))
    assert [(r["id"], r["status"]) for r in rows] == [("1", "ok"), ("1", "skipped"), ("2", "failed")]
    assert rows[2]["jackknife"].startswith("not run")


def test_lock_file(batch, tmp_path):
    a = batch.BatchLock(tmp_path / ".batch.lock")
    assert a.acquire() == (True, os.getpid())
    b = batch.BatchLock(tmp_path / ".batch.lock")
    ok, pid = b.acquire()
    assert not ok and pid == os.getpid()                               # held by a live process
    a.release()
    (tmp_path / ".batch.lock").write_text(json.dumps(dict(pid=2**30)))   # dead runner: taken over
    assert b.acquire()[0]
    b.release()
    assert not (tmp_path / ".batch.lock").exists()


def test_jobs_capped_by_memory(batch):
    j, per, why = batch.plan_jobs(100, 30, 1, None, ram_gb=128)
    assert j == 30 and per == 1 and why == "cores"
    j, per, why = batch.plan_jobs(100, 30, 1, None, ram_gb=8)
    assert j * (batch.GB_PER_FIT + batch.GB_PER_WORKER * min(per, 16)) <= 0.85 * 8
    assert j < 30 and "memory" in why
    assert batch.plan_jobs(100, 30, 1, 25, ram_gb=8)[0] == 25           # explicit --jobs wins
    assert batch.plan_jobs(3, 30, 1, None, ram_gb=None)[:2] == (3, 10)


def test_keep_awake_flag(batch, monkeypatch):
    assert batch.make_parser().parse_args(["--allow-sleep"]).allow_sleep
    if os.name != "nt":
        assert batch.keep_awake(True) is False
        return
    import ctypes
    calls = []
    monkeypatch.setattr(ctypes.windll.kernel32, "SetThreadExecutionState",
                        lambda f: calls.append(f) or 1, raising=False)
    assert batch.keep_awake(True) and batch.keep_awake(False)
    assert calls == [0x80000001, 0x80000000]
