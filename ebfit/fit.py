"""Joint light-curve + radial-velocity fit with emcee.

Free parameters (names used everywhere in the outputs):
    P, t0                      period [d], time of primary eclipse [BTJD]
    secosw, sesinw             sqrt(e) cos(omega), sqrt(e) sin(omega)
    cosi                       cos(inclination)
    rsum, k                    r1 + r2 and r2 / r1 (fractional radii)
    J_<band>                   surface-brightness ratio in each photometric band
    norm_<set>, lnjit_<set>    flux normalisation and log jitter per data set
    K1, K2, gamma, lnjit_rv    RV semi-amplitudes, systemic velocity [km/s]
    f_out_rv                   fraction of RV measurements that are outliers
                               (only with EBFitter.rv_outliers, the default)

Limb darkening and third light are held fixed per band (see config.py) unless
freed per band: l3_<band> (Gaussian prior, see L3_RANGE), q1_<band>, q2_<band>
(Kipping 2013).
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from . import model

# Free third light (fraction of the binary's flux) has a Gaussian prior
# centred on the band's THIRD_LIGHT value (0 by default) with width
# BandSettings.l3_sigma (config.THIRD_LIGHT_PRIOR_SIGMA), inside these hard
# bounds. Negative values are allowed: PDCSAP fluxes are already corrected for
# crowding, so the true l3 is ~0 and an over-correction makes it slightly
# negative; a prior truncated at 0 would bias l3 (and so the eclipse depths and
# radii) high. A flat wide prior instead let l3 soak up detrending and
# limb-darkening errors, and l3 trades off directly against the radii. The
# lower bound keeps the model flux (f + l3) / (1 + l3) positive for eclipses
# up to 90% deep.
L3_RANGE = (-0.1, 0.9)
L3_PRIOR_SIGMA = 0.05

# RV outliers (Hogg, Bovy & Lang 2010): each RV measurement (rv1 and rv2
# separately) comes from the orbit with probability 1 - f_out_rv, or from a
# broad outlier distribution with probability f_out_rv. The outlier density
# must not depend on the orbit parameters: one centred on gamma with a width
# proportional to K1 + K2 rewards a larger K for every wild RV (MAP K biased
# up by ~1.5 km/s for K ~ 25 km/s, and by tens of km/s once outliers lie a few
# hundred km/s out). So it is a Gaussian fixed by the data alone (see
# EBFitter.rv_outlier_distribution). Uniform prior on f_out_rv in
# [0, F_OUT_RV_MAX): the orbit must describe the bulk of the data, otherwise
# the jitter grows instead.
F_OUT_RV_MAX = 0.3
RV_OUTLIER_SIGMA_MIN = 50.0   # km/s, floor on the outlier distribution's width

def kipping_to_quadratic(q1, q2):
    """Kipping (2013): uniform q1, q2 in [0,1] map onto all physical (u1, u2)."""
    sq = np.sqrt(q1)
    return 2 * sq * q2, sq * (1 - 2 * q2)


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
    l3: float = 0.0          # fixed value, or the prior centre if fit_l3
    fit_l3: bool = False     # if True, third light is a free parameter l3_<band>
    l3_sigma: float = L3_PRIOR_SIGMA   # width of the Gaussian prior on l3_<band>
    fit_ld: bool = False     # if True, quadratic LD (shared by both stars) is free:
                             # Kipping (2013) q1_<band>, q2_<band>, each in [0, 1]


@dataclass
class EBFitter:
    phot: list
    rv: RVSet | None
    bands: dict                         # band -> BandSettings
    gaussian_priors: dict = field(default_factory=dict)   # name -> (mu, sigma)
    rv_allow_swaps: bool = True   # Gaia sometimes swaps the two stars' RV labels
    rv_outliers: bool = True      # mixture model for outlying RV measurements (f_out_rv)
    rv_outlier_sigma: float | None = None   # km/s; None: from the data (see below)

    def __post_init__(self):
        names = ["P", "t0", "secosw", "sesinw", "cosi", "rsum", "k"]
        names += [f"J_{b}" for b in sorted({p.band for p in self.phot})]
        names += [f"l3_{b}" for b in sorted({p.band for p in self.phot}) if self.bands[b].fit_l3]
        for b in sorted({p.band for p in self.phot}):
            if self.bands[b].fit_ld:
                names += [f"q1_{b}", f"q2_{b}"]
        for p in self.phot:
            names += [f"norm_{p.name}", f"lnjit_{p.name}"]
        names += ["K1", "K2", "gamma"]
        if self.rv is not None:
            names += ["lnjit_rv"]
            if self.rv_outliers:
                names += ["f_out_rv"]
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
        ld1, ld2 = b.ld1, b.ld2
        if b.fit_ld:
            ld1 = ld2 = kipping_to_quadratic(p[f"q1_{pset.band}"], p[f"q2_{pset.band}"])
        f = model.light_curve(pset.t if t is None else t, p["P"], p["t0"], e, omega,
                              inc, r1, r2, p[f"J_{pset.band}"], ld1, ld2,
                              p.get(f"l3_{pset.band}", b.l3))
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
            if n.startswith("l3_") and not L3_RANGE[0] < v < L3_RANGE[1]:
                return -np.inf
            if n[:3] in ("q1_", "q2_") and not 0 < v < 1:
                return -np.inf
        if "f_out_rv" in p and not 0 <= p["f_out_rv"] < F_OUT_RV_MAX:
            return -np.inf
        lp = 0.0
        for b, s in self.bands.items():
            if s.fit_l3 and f"l3_{b}" in p:
                lp += -0.5 * ((p[f"l3_{b}"] - s.l3) / s.l3_sigma) ** 2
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
            ll += self.rv_log_likelihood(p)
        return ll

    @staticmethod
    def _gauss_each(resid, err, lnjit):
        var = err**2 + np.exp(2 * lnjit)
        return -0.5 * (resid**2 / var + np.log(2 * np.pi * var))

    def rv_outlier_distribution(self):
        """(centre, sigma) [km/s] of the Gaussian outlier distribution, fixed by
        the data, not the parameters: the median of all epoch RVs and their
        full range (both stars, outliers included; at least
        RV_OUTLIER_SIGMA_MIN), unless rv_outlier_sigma is given. Every RV then
        lies within ~1 sigma of the centre, so the density is nearly flat over
        the data, like a uniform distribution over the observed range."""
        v = np.r_[self.rv.rv1, self.rv.rv2]
        v = v[np.isfinite(v)]
        centre = float(np.median(v)) if v.size else 0.0
        if self.rv_outlier_sigma is not None:
            return centre, float(self.rv_outlier_sigma)
        return centre, max(float(np.ptp(v)) if v.size else 0.0, RV_OUTLIER_SIGMA_MIN)

    def _rv_terms(self, p):
        """Log densities of each RV measurement, shape (n_epochs, 2) for
        (rv1, rv2) as Gaia labels them: `same` with those labels, `swap` with
        the two stars exchanged, each already mixed with the outlier
        distribution if rv_outliers, and `lout`, the outlier part alone
        (log f + log O; -inf without rv_outliers). NaN where the RV is missing."""
        rv = self.rv
        v1, v2 = self.model_rv(p, rv.t)
        j = p["lnjit_rv"]
        obs, err = np.c_[rv.rv1, rv.rv2], np.c_[rv.err1, rv.err2]
        same = self._gauss_each(obs - np.c_[v1, v2], err, j)
        swap = self._gauss_each(obs - np.c_[v2, v1], err, j)
        if not self.rv_outliers:
            return same, swap, np.where(np.isnan(same), np.nan, -np.inf)
        f = p["f_out_rv"]
        centre, sig = self.rv_outlier_distribution()
        lout = self._gauss_each(obs - centre, np.sqrt(err**2 + sig**2), -np.inf)
        lout = lout + (np.log(f) if f > 0 else -np.inf)
        lgood = np.log1p(-f)
        with np.errstate(invalid="ignore"):     # missing RVs stay NaN
            return np.logaddexp(lgood + same, lout), np.logaddexp(lgood + swap, lout), lout

    @staticmethod
    def _epoch_sum(x):
        return np.sum(np.where(np.isfinite(x), x, 0.0), axis=1)   # missing RV -> no information

    def rv_log_likelihood(self, p):
        """Per epoch, either the labels are right or the two stars are swapped.
        With rv_allow_swaps the epoch likelihood is the equal-weight mixture of
        both; away from conjunction one term dominates, so a swapped epoch costs
        nothing but log 2 instead of wrecking K1 and K2. With rv_outliers each
        measurement's density is itself a mixture of the orbit N and the broad
        outlier distribution O, so that one star's bad RV neither inflates the
        jitter nor decides the labelling:
            L_epoch = 1/2 prod_c [(1-f) N(rv_c | v_c ) + f O(rv_c)]
                    + 1/2 prod_c [(1-f) N(rv_c | v_c') + f O(rv_c)]
        (c' the other star; c runs over the non-missing RVs)."""
        same, swap, _ = self._rv_terms(p)
        same, swap = self._epoch_sum(same), self._epoch_sum(swap)
        if not self.rv_allow_swaps:
            return float(np.sum(same))
        return float(np.sum(np.logaddexp(same, swap) - np.log(2)))

    def rv_swap_probability(self, p):
        """Posterior probability, per epoch, that the Gaia labels are swapped."""
        same, swap, _ = self._rv_terms(p)
        d = self._epoch_sum(same) - self._epoch_sum(swap)
        return 1 / (1 + np.exp(np.clip(d, -700, 700)))

    def rv_outlier_probability(self, p):
        """Posterior probability that each RV measurement is an outlier,
        marginalised over the labelling (if rv_allow_swaps); shape
        (n_epochs, 2) for (rv1, rv2) as Gaia labels them. NaN where the RV is
        missing, 0 without rv_outliers."""
        same, swap, lout = self._rv_terms(p)
        q = np.nan_to_num(np.exp(lout - same))
        if self.rv_allow_swaps:
            ps = self.rv_swap_probability(p)[:, None]
            q = (1 - ps) * q + ps * np.nan_to_num(np.exp(lout - swap))
        return np.where(np.isnan(same), np.nan, q)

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
              "rsum": 1e-3, "k": 1e-3, "K1": 0.1, "K2": 0.1, "gamma": 0.1,
              "f_out_rv": 0.005}
        return np.array([sc.get(n, 1e-3) for n in self.names])

    def sample(self, theta0, nwalkers=None, nsteps=5000, progress=True, seed=42,
               processes=None):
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
        # emcee evaluates half the walkers at a time, so more workers don't help
        nproc = min(max(1, (os.cpu_count() or 1) - 1), nwalkers // 2, processes or 10**6)
        if nproc > 1:
            methods = mp.get_all_start_methods()
            if "fork" in methods:
                ctx, init = mp.get_context("fork"), {}
            else:   # Windows/macOS spawn: ship the fitter to each worker once
                ctx, init = mp.get_context("spawn"), dict(initializer=_set_active,
                                                          initargs=(self,))
            with ctx.Pool(nproc, **init) as pool:
                sampler = emcee.EnsembleSampler(nwalkers, ndim, _log_prob_active, pool=pool)
                sampler.run_mcmc(p0, nsteps, progress=progress)
        else:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, self.log_prob)
            sampler.run_mcmc(p0, nsteps, progress=progress)
        return sampler


_ACTIVE = None


def _set_active(fitter):
    """Pool initializer for spawn-based workers (Windows)."""
    global _ACTIVE
    _ACTIVE = fitter


def _log_prob_active(theta):
    """Module-level wrapper so worker processes can call the fitter."""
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
