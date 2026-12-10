import os

import numpy as np
import pytest
import pandas as pd

import config
from ebfit import model, pipeline


def test_parallel_jacobian_matches_serial_optimise():
    """optimise(workers=2) (Jacobian columns spread over processes) gives the same
    MAP as the serial run: the column evaluations are independent and identical."""
    t = np.linspace(0, 10, 300)
    P, t0 = 2.0, 0.3
    rng = np.random.default_rng(5)
    f = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88), 0.1, 0.09, 0.8)
    tt = np.arange(0, 6, 10 / 1440)
    ft = model.light_curve(tt, P, t0, 0.0, np.pi / 2, np.radians(88), 0.1, 0.09, 0.8)
    phot = {"g": pd.DataFrame(dict(time_btjd=t, flux=f + 1e-3 * rng.standard_normal(t.size),
                                   flux_err=1e-3, band="G")),
            "tess": pd.DataFrame(dict(time_btjd=tt, flux=ft + 5e-4 * rng.standard_normal(tt.size),
                                      flux_err=5e-4, band="TESS"))}
    tr = np.linspace(0, 10, 12)
    v1, v2 = model.radial_velocities(tr, P, t0, 0.0, np.pi / 2, 80, 90, 5)
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1, rv1_err=1.0, rv2=v2, rv2_err=1.0))
    fitter = pipeline.make_fitter(phot, rv, config)
    guess = dict(P=P, t0=t0 + 1e-3, secosw=0.0, sesinw=0.0, cosi=np.cos(np.radians(87.5)),
                 rsum=0.2, k=0.85, J_G=0.8, J_TESS=0.8, norm_g=1.0, norm_tess=1.0,
                 lnjit_g=-8.0, lnjit_tess=-8.0, K1=80.0, K2=90.0, gamma=5.0,
                 lnjit_rv=-3.0, f_out_rv=0.02)
    theta0 = fitter.initial_vector({k: v for k, v in guess.items() if k in fitter.names})
    a = fitter.optimise(theta0, max_rounds=2, verbose=False, workers=1)
    b = fitter.optimise(theta0, max_rounds=2, verbose=False, workers=2)
    np.testing.assert_allclose(b, a, rtol=1e-12, atol=0)


class _DyingFitter:
    """residual_vector kills its worker process (a crash the pool can't report)."""

    def residual_vector(self, theta):
        os._exit(3)


def test_jacobian_pool_raises_when_a_worker_dies():
    """A1: map() polls and raises instead of waiting forever for a dead worker."""
    import time
    from ebfit import fit
    with fit._JacobianPool(_DyingFitter(), 2) as jp:
        t0 = time.time()
        with pytest.raises(RuntimeError, match="worker process died"):
            jp.map([np.zeros(1), np.zeros(1)])
        assert time.time() - t0 < 30


def test_worker_initialiser_ignores_sigint_and_reports_errors(tmp_path):
    """A1: workers ignore Ctrl-C; a failed start-up is raised by the tasks (so it
    reaches the parent, also from a console-less pythonw worker, A7)."""
    import signal
    from ebfit import fit
    old = signal.getsignal(signal.SIGINT)
    try:
        fit._load_active(str(tmp_path / "missing.pkl"))
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
        with pytest.raises(RuntimeError, match="failed to start"):
            fit._residual_active(np.zeros(1))
    finally:
        signal.signal(signal.SIGINT, old)
        fit._INIT_ERROR = None


def test_pool_start_failure_cleans_up_and_stale_temp_sweep(tmp_path, monkeypatch):
    """A6: an error while starting the pool removes the temp pickle and restores
    _ACTIVE; stale ebfit_*.pkl files (older than a day) are swept."""
    import multiprocessing as mp
    import tempfile
    import time
    from ebfit import fit
    old = tmp_path / "ebfit_old.pkl"
    new = tmp_path / "ebfit_new.pkl"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    os.utime(old, (time.time() - 2 * 86400,) * 2)
    assert fit.sweep_stale_temp(tmpdir=tmp_path) == 1 and not old.exists() and new.exists()

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if "fork" in mp.get_all_start_methods():
        pytest.skip("temp pickle only used with spawn")

    def boom(*a, **k):
        raise OSError("cannot start workers")
    monkeypatch.setattr(mp.context.SpawnContext, "Pool", boom)
    before = fit._ACTIVE
    jp = fit._JacobianPool(object(), 2)
    with pytest.raises(OSError):
        with jp:
            pass
    assert jp._tmp is None and fit._ACTIVE is before
    assert not [f for f in tmp_path.glob("ebfit_*.pkl") if f != new]


def test_windowless_spawn_restores_state():
    """A7: pythonw.exe of the base interpreter for spawn workers on Windows, and
    the executable / __PYVENV_LAUNCHER__ put back afterwards."""
    import multiprocessing as mp
    from multiprocessing import spawn
    from ebfit import fit
    ctx = mp.get_context("spawn")
    exe0, env0 = spawn.get_executable(), os.environ.get("__PYVENV_LAUNCHER__")
    with fit._windowless_spawn(ctx):
        if os.name == "nt" and fit._pythonw():
            assert spawn.get_executable().lower().endswith("pythonw.exe")
    assert spawn.get_executable() == exe0 and os.environ.get("__PYVENV_LAUNCHER__") == env0
