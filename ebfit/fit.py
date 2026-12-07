"""Joint light-curve + radial-velocity fit with emcee.

Free parameters (names used everywhere in the outputs):
    P, t0                      period [d], time of primary eclipse [BTJD]
    secosw, sesinw             sqrt(e) cos(omega), sqrt(e) sin(omega)
    cosi                       cos(inclination)
    rsum, k                    r1 + r2 and r2 / r1 (fractional radii)
    J_<band>                   surface-brightness ratio in each photometric band
    norm_<set>, lnjit_<set>    flux normalisation and log jitter per data set
    K1, K2, gamma, lnjit_rv    RV semi-amplitudes, systemic velocity [km/s]

Limb darkening and third light are held fixed per band (see config.py).
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from . import model


@dataclass
class PhotSet:
    name: str            # e.g. "gaia_G" or "tess_s14"
    band: str            # e.g. "G" or "TESS"; sets sharing a band share J, LD, l3
    t: np.ndarray        # BTJD
    flux: np.ndarray     # relative flux (any normalisation)
    err: np.ndarray


@dataclass
class RVSet:
    t: np.ndarray        # BTJD
    rv1: np.ndarray      # km/s, NaN where missing
    err1: np.ndarray
    rv2: np.ndarray
    err2: np.ndarray


@dataclass
class BandSettings:
    ld1: tuple = (0.5, 0.2)
    ld2: tuple = (0.5, 0.2)
    l3: float = 0.0


@dataclass
class EBFitter:
    phot: list
    rv: RVSet | None
    bands: dict                         # band -> BandSettings
    gaussian_priors: dict = field(default_factory=dict)   # name -> (mu, sigma)

    def __post_init__(self):
        names = ["P", "t0", "secosw", "sesinw", "cosi", "rsum", "k"]
        names += [f"J_{b}" for b in sorted({p.band for p in self.phot})]
        for p in self.phot:
            names += [f"norm_{p.name}", f"lnjit_{p.name}"]
        names += ["K1", "K2", "gamma"]
        if self.rv is not None:
            names += ["lnjit_rv"]
        self.names = names
        self.idx = {n: i for i, n in enumerate(names)}
        if self.rv is None and not {"K1", "K2"} <= set(self.gaussian_priors):
            raise ValueError("Need epoch RVs or Gaussian priors on K1 and K2 "
                             "(e.g. from the Gaia orbit solution) to get masses.")

    # ------------------------------------------------------------------ utils
    def unpack(self, theta):
        return {n: theta[i] for n, i in self.idx.items()}

    @staticmethod
    def orbit(p):
        e = p["secosw"] ** 2 + p["sesinw"] ** 2
        omega = np.arctan2(p["sesinw"], p["secosw"])
        inc = np.arccos(p["cosi"])
        r1 = p["rsum"] / (1 + p["k"])
        r2 = p["rsum"] * p["k"] / (1 + p["k"])
        return e, omega, inc, r1, r2

    def model_flux(self, p, pset, t=None):
        e, omega, inc, r1, r2 = self.orbit(p)
        b = self.bands[pset.band]
        f = model.light_curve(pset.t if t is None else t, p["P"], p["t0"], e, omega,
                              inc, r1, r2, p[f"J_{pset.band}"], b.ld1, b.ld2, b.l3)
        return p[f"norm_{pset.name}"] * f

    def model_rv(self, p, t):
        e, omega, *_ = self.orbit(p)
        return model.radial_velocities(t, p["P"], p["t0"], e, omega,
                                       p["K1"], p["K2"], p["gamma"])

    # ------------------------------------------------------------- posterior
    def log_prior(self, p):
        e = p["secosw"] ** 2 + p["sesinw"] ** 2
        if not (0 <= e < 0.9 and 0 <= p["cosi"] < 1 and 0 < p["rsum"] < 0.8
                and 0.1 < p["k"] < 10 and p["P"] > 0
                and p["K1"] > 0 and p["K2"] > 0):
            return -np.inf
        for n, v in p.items():
            if n.startswith("J_") and not 0 < v < 20:
                return -np.inf
            if n.startswith("lnjit") and not -15 < v < 5:
                return -np.inf
        lp = 0.0
        for n, (mu, sig) in self.gaussian_priors.items():
            lp += -0.5 * ((p[n] - mu) / sig) ** 2
        return lp

    @staticmethod
    def _gauss(resid, err, lnjit):
        var = err**2 + np.exp(2 * lnjit)
        return -0.5 * np.sum(resid**2 / var + np.log(2 * np.pi * var))

    def log_likelihood(self, p):
        ll = 0.0
        for s in self.phot:
            ll += self._gauss(s.flux - self.model_flux(p, s), s.err, p[f"lnjit_{s.name}"])
        if self.rv is not None:
            v1, v2 = self.model_rv(p, self.rv.t)
            for obs, err, mod in ((self.rv.rv1, self.rv.err1, v1),
                                  (self.rv.rv2, self.rv.err2, v2)):
                m = np.isfinite(obs)
                ll += self._gauss(obs[m] - mod[m], err[m], p["lnjit_rv"])
        return ll

    def log_prob(self, theta):
        p = self.unpack(theta)
        lp = self.log_prior(p)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(p)
        return lp + ll if np.isfinite(ll) else -np.inf

    # ------------------------------------------------------------- fitting
    def initial_vector(self, guess: dict):
        missing = [n for n in self.names if n not in guess]
        if missing:
            raise ValueError(f"Initial guess missing: {missing}")
        return np.array([guess[n] for n in self.names], float)

    def optimise(self, theta0, max_rounds=8, tol=0.05, verbose=True):
        """Maximum a posteriori estimate: repeated Powell passes until the log
        posterior improves by less than `tol` (Powell copes far better than
        Nelder-Mead with ~15-20 correlated parameters)."""
        theta = np.array(theta0, float)

        def nlp(x):
            v = self.log_prob(x)
            return -v if np.isfinite(v) else 1e25

        last = -nlp(theta)
        for i in range(max_rounds):
            theta = minimize(nlp, theta, method="Powell",
                             options=dict(maxfev=200 * len(theta), xtol=1e-8, ftol=1e-10)).x
            now = -nlp(theta)
            if verbose:
                print(f"  optimise round {i + 1}: log posterior = {now:.2f}")
            if now - last < tol:
                break
            last = now
        return theta

    def default_scales(self):
        """Initial walker scatter for each parameter."""
        sc = {"P": 1e-6, "t0": 1e-4, "secosw": 1e-3, "sesinw": 1e-3, "cosi": 1e-3,
              "rsum": 1e-3, "k": 1e-3, "K1": 0.1, "K2": 0.1, "gamma": 0.1}
        return np.array([sc.get(n, 1e-3) for n in self.names])

    def sample(self, theta0, nwalkers=None, nsteps=5000, progress=True, seed=42):
        import emcee
        ndim = len(theta0)
        nwalkers = nwalkers or max(4 * ndim, 32)
        rng = np.random.default_rng(seed)
        p0 = theta0 + self.default_scales() * rng.standard_normal((nwalkers, ndim))
        for i in range(nwalkers):                       # make sure all start valid
            while not np.isfinite(self.log_prob(p0[i])):
                p0[i] = theta0 + self.default_scales() * rng.standard_normal(ndim)
        import multiprocessing as mp
        global _ACTIVE
        _ACTIVE = self
        ncpu = max(1, (os.cpu_count() or 1) - 1)
        if ncpu > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(ncpu) as pool:
                sampler = emcee.EnsembleSampler(nwalkers, ndim, _log_prob_active, pool=pool)
                sampler.run_mcmc(p0, nsteps, progress=progress)
        else:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, self.log_prob)
            sampler.run_mcmc(p0, nsteps, progress=progress)
        return sampler


_ACTIVE = None


def _log_prob_active(theta):
    """Module-level wrapper so worker processes (forked) can call the fitter."""
    return _ACTIVE.log_prob(theta)


def derived_samples(fitter: EBFitter, flat):
    """Posterior samples of e, omega, i, r1, r2 and absolute parameters."""
    from .physics import absolute_parameters
    p = {n: flat[:, i] for n, i in fitter.idx.items()}
    e, omega, inc, r1, r2 = EBFitter.orbit(p)
    out = dict(e=e, omega_deg=np.degrees(omega) % 360, inc_deg=np.degrees(inc), r1=r1, r2=r2)
    out.update(absolute_parameters(p["P"], e, inc, p["K1"], p["K2"], r1, r2))
    return out


def summarise(samples: dict):
    """median, -1sigma, +1sigma for each array in a dict."""
    res = {}
    for k, v in samples.items():
        lo, med, hi = np.percentile(v, [15.865, 50, 84.135])
        res[k] = dict(value=float(med), err_minus=float(med - lo), err_plus=float(hi - med))
    return res
