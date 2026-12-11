"""Fast (Laplace) error estimate: Gaussian approximation to the posterior at the MAP.

    python scripts/08_fast_errors.py --id 3205743218707306112
    python scripts/08_fast_errors.py --id 3205743218707306112 --workers 4

Builds the same fitter and MAP as step 4 (all step-4 flags are accepted), then
takes the Hessian of the log posterior by central finite differences. Like the
MCMC, it uses the posterior marginalised over the eclipse-window baselines. It
inverts the Hessian to a covariance, draws Gaussian samples and pushes them
through the same derived-parameter code as the MCMC. It takes minutes, not hours,
so use it while the model is still changing and keep the MCMC for final numbers.
If results/<id>/summary.json holds an MCMC result, the two are compared.

Two passes: the first uses the walker start scales as steps; the second uses
0.2 x the first pass's sigma, so every step is a fixed fraction of its own
posterior width. It is only a Gaussian approximation: strongly non-Gaussian
posteriors (a boundary, a skewed eccentricity, a bimodal swap) need the MCMC.
Writes results/<id>/fast_errors.json.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from ebfit import fit  # noqa: E402

KEYS = ("M1", "M2", "R1", "R2", "inc_deg", "e", "r1", "r2", "a")


def _step4():
    spec = importlib.util.spec_from_file_location("fit_system", ROOT / "scripts" / "04_fit_system.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _below_normal_priority():
    """Keep the machine responsive (Windows only; no-op elsewhere)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32")
        # explicit types: with ctypes' default int the 64-bit pseudo-handle of
        # GetCurrentProcess() is truncated and the call fails silently
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.SetPriorityClass.restype = wintypes.BOOL
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000):   # BELOW_NORMAL_PRIORITY_CLASS
            print("  WARNING: could not lower the process priority", flush=True)


_F = None


def _init(fitter):
    global _F
    _F = fitter


def _lp(th):
    return _F.log_prob(th)


def hessian(f_many, x0, h):
    """Central-difference Hessian of f at x0 with per-parameter steps h.
    f_many maps a list of vectors to a list of values (serial or pooled)."""
    n = len(x0)
    pts = [x0]
    for i in range(n):
        for s in (+1, -1):
            x = x0.copy(); x[i] += s * h[i]; pts.append(x)
    for i in range(n):
        for j in range(i + 1, n):
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                x = x0.copy(); x[i] += si * h[i]; x[j] += sj * h[j]; pts.append(x)
    v = np.asarray(f_many(pts), float)
    if not np.all(np.isfinite(v)):
        bad = int(np.sum(~np.isfinite(v)))
        raise RuntimeError(f"{bad} of {len(v)} log-posterior evaluations are not finite "
                           "(a step crossed a prior boundary); reduce the steps")
    f0, k = v[0], 1
    H = np.zeros((n, n))
    for i in range(n):
        H[i, i] = (v[k] - 2 * f0 + v[k + 1]) / h[i] ** 2
        k += 2
    for i in range(n):
        for j in range(i + 1, n):
            pp, pm, mp, mm = v[k:k + 4]
            H[i, j] = H[j, i] = (pp - pm - mp + mm) / (4 * h[i] * h[j])
            k += 4
    return H


def covariance(H, names):
    try:
        C = np.linalg.inv(-H)
        np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        w = np.linalg.eigvalsh(-H)
        raise RuntimeError(f"Hessian not negative definite (smallest eigenvalue of -H {w.min():.3g}): "
                           "the MAP is not a clean maximum or a parameter is unconstrained") from None
    return C


def main():
    s4 = _step4()
    ap = s4.make_parser()
    ap.add_argument("--workers", type=int, default=1,
                    help="processes for the Hessian evaluations (default 1)")
    ap.add_argument("--nsamples", type=int, default=50000)
    ap.add_argument("--fix-params", default=None, metavar="REGEX",
                    help="also report errors CONDITIONAL on the parameters whose names match REGEX "
                         "being fixed at the MAP (e.g. '^lnjit_tess'), next to the marginal errors: "
                         "tests whether those nuisance parameters can be fixed instead of sampled")
    args = ap.parse_args()
    _below_normal_priority()
    t0 = time.time()
    ctx = s4.prepare(args)
    fitter, theta = ctx["fitter"], np.asarray(ctx["theta_map"], float)
    fitter.marginalise_baselines = bool(fitter._win) and config.MARGINALISE_BASELINES_MCMC
    t_map = time.time() - t0
    print(f"\nMAP ready ({t_map:.0f} s); Hessian over {len(theta)} parameters"
          f" = {1 + 2 * len(theta) + 2 * len(theta) * (len(theta) - 1)} evaluations per pass", flush=True)

    pool = None
    if args.workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(fitter,))
        f_many = lambda pts: pool.map(_lp, pts, chunksize=8)          # noqa: E731
    else:
        f_many = lambda pts: [fitter.log_prob(p) for p in pts]          # noqa: E731
    try:
        h = fitter.default_scales().copy()
        H = hessian(f_many, theta, h)
        C = covariance(H, fitter.names)
        h = 0.2 * np.sqrt(np.diag(C))
        H = hessian(f_many, theta, h)
        C = covariance(H, fitter.names)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    t_h = time.time() - t0 - t_map
    sig = np.sqrt(np.diag(C))

    rng = np.random.default_rng(1)
    flat = rng.multivariate_normal(theta, C, size=args.nsamples)
    der = fit.derived_samples(fitter, flat)
    der["k"], der["rsum"] = flat[:, fitter.idx["k"]], flat[:, fitter.idx["rsum"]]
    tess = [s for s in fitter.phot if s.band == "TESS"]
    if tess:   # TESS light ratio as the light-ratio prior defines it: mean of -2.5 log10(J_set k^2)
        jn = list(dict.fromkeys(f"J_{s.name}" if f"J_{s.name}" in fitter.idx else "J_TESS" for s in tess))
        dm = np.mean([-2.5 * np.log10(flat[:, fitter.idx[n]] * der["k"] ** 2) for n in jn], axis=0)
        der["dm_TESS"], der["L2_L1_TESS"] = dm, 10 ** (-0.4 * dm)
    fast = fit.summarise({k: der[k] for k in (*KEYS, "k", "rsum", "dm_TESS", "L2_L1_TESS") if k in der})

    out = ctx["out"]
    mcmc = None
    sp = out / "summary.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        if not s.get("map_only", True):
            mcmc = s["derived"]
    print(f"\nFast (Laplace) errors, {t_map + t_h:.0f} s in all (MAP {t_map:.0f} s, Hessian {t_h:.0f} s):")
    print(f"  {'':8s} {'value':>10s} {'fast err':>10s}" + (f" {'MCMC value':>11s} {'MCMC err':>10s} {'ratio':>6s}" if mcmc else ""))
    rows = {}
    for k in fast:
        d = fast[k]
        e = 0.5 * (d["err_minus"] + d["err_plus"])
        line = f"  {k:8s} {d['value']:10.5g} {e:10.3g}"
        row = dict(value=d["value"], err=e)
        if mcmc and k in mcmc:
            m = mcmc[k]
            em = 0.5 * (m["err_minus"] + m["err_plus"])
            line += f" {m['value']:11.5g} {em:10.3g} {e / em:6.2f}"
            row.update(mcmc_value=m["value"], mcmc_err=em, ratio=e / em)
        rows[k] = row
        print(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fast_errors.json").write_text(json.dumps(dict(
        method="Laplace (finite-difference Hessian at the MAP, baselines marginalised)",
        seconds=dict(map=t_map, hessian=t_h), derived=rows,
        fitted=dict(zip(fitter.names, map(float, theta))),
        fitted_sigma=dict(zip(fitter.names, map(float, sig))),
        options=ctx["extra"].get("options"), light_ratio=ctx["extra"].get("light_ratio"),
        red_noise=ctx["extra"].get("red_noise")), indent=1, default=_jsonable))
    print(f"Written {out / 'fast_errors.json'}")
    np.savez_compressed(out / "fast_errors_hessian.npz", hessian=H, theta=theta, names=np.array(fitter.names))

    if args.fix_params:
        import re
        fixed = np.array([bool(re.search(args.fix_params, n)) for n in fitter.names])
        if not fixed.any():
            print(f"--fix-params {args.fix_params!r} matches no parameter")
            return
        free = ~fixed
        # conditional covariance of the free parameters given the fixed ones at the MAP:
        # the inverse of the free-free block of -H (marginal: the free-free block of inv(-H))
        Cc = np.linalg.inv(-H[np.ix_(free, free)])
        flat_c = np.tile(theta, (args.nsamples, 1))
        flat_c[:, free] = rng.multivariate_normal(theta[free], Cc, size=args.nsamples)
        der_c = fit.derived_samples(fitter, flat_c)
        cond = fit.summarise({k: der_c[k] for k in KEYS if k in der_c})
        # the parameters that move most: free-parameter sigma ratio, conditional / marginal
        rs = np.sqrt(np.diag(Cc)) / sig[free]
        names_free = [n for n, f in zip(fitter.names, free) if f]
        worst = sorted(zip(rs, names_free))[:5]
        print(f"\nFixing {int(fixed.sum())} parameters matching {args.fix_params!r} at the MAP:")
        print(f"  {'':8s} {'marginal':>10s} {'fixed':>10s} {'ratio':>6s}")
        rows_c = {}
        for k in KEYS:
            if k not in cond:
                continue
            em = rows[k]["err"]
            ec = 0.5 * (cond[k]["err_minus"] + cond[k]["err_plus"])
            rows_c[k] = dict(err_marginal=em, err_fixed=ec, ratio=ec / em,
                             shift_sigma=(cond[k]["value"] - fast[k]["value"]) / em)
            print(f"  {k:8s} {em:10.3g} {ec:10.3g} {ec / em:6.3f}")
        print("  free parameters whose sigma shrinks most (fixed / marginal): "
              + ", ".join(f"{n} {r:.3f}" for r, n in worst))
        (out / "fast_errors_fixed.json").write_text(json.dumps(dict(
            fix_params=args.fix_params, n_fixed=int(fixed.sum()), derived=rows_c,
            free_sigma_ratio=dict(zip(names_free, map(float, rs)))), indent=1))
        print(f"Written {out / 'fast_errors_fixed.json'}")


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


if __name__ == "__main__":
    main()
