"""Joint light-curve + radial-velocity fit with emcee.

Free parameters (names used everywhere in the outputs):
    P, t0                      period [d], time of primary eclipse [BTJD]
    secosw, sesinw             sqrt(e) cos(omega), sqrt(e) sin(omega)
    cosi                       cos(inclination)
    rsum, k                    r1 + r2 and r2 / r1 (fractional radii)
    J_<band>                   surface-brightness ratio in each photometric band,
      or J_<set>               one per data set (BandSettings.j_per_set: spots
                               change the ratio from one TESS sector to the next)
    norm_<set>, lnjit_<set>    flux normalisation and log jitter per data set
                               (no norm_<set> for sets with eclipse windows:
                               there the normalisation is profiled, see below)
    K1, K2, gamma, lnjit_rv    RV semi-amplitudes, systemic velocity [km/s]
    f_out_rv                   fraction of RV measurements that are outliers
                               (only with EBFitter.rv_outliers, the default)

Optional, per band (BandSettings):
    l3_<band>                  free third light (fit_l3; Gaussian prior, see L3_RANGE)
    l3_<set>                   third light per data set (l3_per_set; Gaussian
                               prior of width l3_set_sigma around the band value,
                               fixed or l3_<band>): crowding corrections differ
                               between sectors
    With BandSettings.l3_from_gaia, sets with a Gaia-based third light
    (PhotSet.l3_gaia, l3_gaia_sigma, l3_gaia_weight: ebfit.contamination)
    use it, and l3_<band> (or the fixed l3) is ONE common OFFSET d acting on
    set s with the set's sensitivity w_s = l3_gaia_weight (prior on d:
    centre l3, width l3_sigma = the error shared by all sectors, for a
    sector of median sensitivity). Without per-set l3, set s has
    l3 = l3_gaia(s) + w_s d. A per-set l3_<set> has a Gaussian prior of
    width l3_gaia_sigma (the independent part only: the common part is
    carried by d, never folded into the per-set widths) around
    l3_gaia(s) + w_s d. Sets without a Gaia value behave as without
    l3_from_gaia.
    limb darkening (fit_ld), law ld_law = "quad" or "power2":
      shared by both stars:    q1_<band>, q2_<band> (quad, Kipping 2013) or
                               h1_<band>, h2_<band> (power-2, Maxted 2018)
      per star ("per_star"):   u1a_, u2a_, u1b_, u2b_<band> (quad, star a = primary)
                               or h1a_, h2a_, h1b_, h2b_<band> (power-2)
      with Gaussian priors of widths ld_prior_sigma around ld1, ld2 (e.g. from
      ebfit.ld: theoretical tables) if given. h1, h2 live in the box
      0 < h1 < 1, 0 < h2 < H2_MAX, which maps onto valid laws (c > 0, alpha > 0),
      optionally with a wall at I(0) = h1 - h2 >= ld_i0_min (see LD_I0_WALL).

Exposure time: each PhotSet has an exposure time texp and a number of
sub-samples nsub; with nsub > 1 the eclipse model is averaged over the
exposure (model.eclipse_losses_integrated), e.g. 5 sub-samples for TESS 2-min
data (unsmeared, r1 and r2 come out ~0.05% too large).

Eclipse windows (variable projection): a photometric set may carry, per point,
the index of the eclipse window it falls in (PhotSet.win, -1 outside). In each
window the model is multiplied by a polynomial in time (degree
BandSettings.baseline_deg) whose coefficients are solved by weighted linear
least squares at every likelihood call, so the eclipses can be fitted on raw
(undetrended) flux with a local baseline per eclipse. Points outside windows
(pipeline.eclipse_window_sets no longer produces any) would get one profiled
constant (the normalisation) and share the set's jitter. The baselines are profiled
(maximised), not sampled: the MCMC then explores the profile posterior of the
other parameters, which for ~100+ points per window and 2-3 coefficients is
practically the marginal one. EBFitter.marginalise_baselines adds the exact
Gaussian marginalisation term (flat priors on the coefficients) instead.
"""

from __future__ import annotations

import os
import sys
import time

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar

from . import ld as ldmod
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
L3_SET_PRIOR_SIGMA = 0.02   # per-set l3 around the band value (sector-to-sector crowding)
# Per-set l3 (PhotSet.crowdsap known): PDCSAP has had (1 - CROWDSAP) of the
# aperture flux removed, so the physical region is l3 >= CROWDSAP - 1 (no
# negative contamination). The lower bound is that minus L3_SET_SLACK, but not
# below L3_SET_LOWER_FLOOR, and the prior width grows with the crowding:
# sigma_set = max(l3_set_sigma, L3_SET_SIGMA_CROWD * (1 - CROWDSAP)).
L3_SET_SLACK = 0.05
L3_SET_LOWER_FLOOR = -0.6
L3_SET_SIGMA_CROWD = 0.1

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

E_MAX = 0.9

# Power-2 limb darkening is fitted as Maxted's (2018) h1 = I(1/2), h2 = I(1/2) - I(0)
# in the box 0 < h1 < 1, 0 < h2 < H2_MAX. Inside it c = 1 - h1 + h2 > h2 > 0 and
# alpha = log2(c / h2) > 0 (power2_valid checks this explicitly). h2 < h1 is NOT
# imposed: the Claret & Southworth (2023) PHOENIX values have c > 1 (I(0) < 0)
# below Teff ~ 3250 K, i.e. h2 > h1 is allowed there. An upper bound of 1 on h2
# came close to the tabulated values of the coolest stars.
H2_MAX = 1.5
# Optional lower limit on the limb intensity I(0) = h1 - h2 of fitted power-2
# laws (BandSettings.ld_i0_min, config.LD_I0_MIN, driver flag --ld-i0-min): a
# one-sided Gaussian "wall" of width LD_I0_WALL below the limit, i.e. a
# violation by LD_I0_WALL costs 1 in chi^2. A wall rather than a hard bound,
# because the least-squares box cannot express a bound on h2 - h1 and a hard
# cut would make the MAP sit on a -inf edge of the MCMC posterior.
LD_I0_WALL = 0.002


def power2_valid(c, alpha):
    """True for a usable power-2 law: finite c > 0 and alpha > 0. Inside the
    h box this always holds (see above): it is kept as a cheap guard for
    laws given in (c, alpha) directly."""
    return bool(np.isfinite(c) and np.isfinite(alpha) and c > 0 and alpha > 0)


def kipping_to_quadratic(q1, q2):
    """Kipping (2013): uniform q1, q2 in [0,1] map onto all physical (u1, u2)."""
    sq = np.sqrt(q1)
    return 2 * sq * q2, sq * (1 - 2 * q2)


def quadratic_to_kipping(u1, u2):
    return (u1 + u2) ** 2, u1 / (2 * (u1 + u2))


@dataclass
class PhotSet:
    name: str            # e.g. "gaia_G" or "tess_s14"
    band: str            # e.g. "G" or "TESS"; sets sharing a band share LD (and J, l3 unless per set)
    t: np.ndarray        # BTJD
    flux: np.ndarray     # relative flux (any normalisation)
    err: np.ndarray
    win: np.ndarray | None = None    # eclipse-window index per point, -1 outside (see module doc)
    xwin: np.ndarray | None = None   # (t - window centre) / window half-width, for the baseline
    texp: float = 0.0    # exposure (integration) time [d]; the model is averaged over it
    nsub: int = 1        # sub-samples per exposure (1: instantaneous model, e.g. Gaia, TESS 20 s)
    crowdsap: float = float("nan")   # SPOC CROWDSAP of this set (NaN: unknown); sets the per-set l3 bounds/prior
    l3_gaia: float = float("nan")    # third light implied by Gaia DR3 neighbours (NaN: none), and
    l3_gaia_sigma: float = float("nan")   # its per-set (independent) error: used with l3_from_gaia
    l3_gaia_weight: float = 1.0      # sensitivity of this set's l3 to the band's common offset
    # Red-noise inflation (ebfit.rednoise): with fit_jitter False the set has no lnjit_<set>;
    # err is then the TOTAL per-point sigma, beta x sqrt(err0^2 + jitter_MAP^2), the white
    # jitter frozen at its MAP value (so the jitter cannot shrink to undo beta)
    fit_jitter: bool = True
    beta: float = 1.0                # red-noise factor folded into err (1: none)
    jitter_frozen: float = float("nan")   # the frozen white jitter [flux units] (reporting)

    @property
    def windowed(self):
        return self.win is not None and bool(np.any(self.win >= 0))


@dataclass
class RVSet:
    t: np.ndarray        # BTJD
    rv1: np.ndarray      # km/s, NaN where missing
    err1: np.ndarray
    rv2: np.ndarray
    err2: np.ndarray


@dataclass
class BandSettings:
    ld1: tuple = (0.5, 0.2)  # coefficients of ld_law for star 1 (fixed, or prior centre)
    ld2: tuple = (0.5, 0.2)
    l3: float = 0.0          # fixed value, or the prior centre if fit_l3
    fit_l3: bool = False     # if True, third light is a free parameter l3_<band>
    l3_sigma: float = L3_PRIOR_SIGMA   # width of the Gaussian prior on l3_<band>
    fit_ld: bool | str = False   # False; True or "shared": one law for both stars;
                                 # "per_star": each star its own coefficients
    ld_law: str = "quad"         # "quad" (u1, u2) or "power2" (c, alpha)
    ld_prior_sigma: tuple | None = None   # Gaussian prior widths on the fitted LD
                                 # coefficients: (u1, u2) for quad (per star), (h1, h2)
                                 # for power2, centred on ld1/ld2. None: uniform
    j_per_set: bool = False      # surface-brightness ratio J_<set> per data set
                                 # (if the band has more than one set; else J_<band>)
    l3_per_set: bool = False     # third light l3_<set> per data set
    l3_set_sigma: float = L3_SET_PRIOR_SIGMA
    l3_from_gaia: bool = False   # sets with a finite PhotSet.l3_gaia take their l3 (prior) from it
    baseline_deg: int = 2       # polynomial degree of the eclipse-window baselines
    ld_i0_min: float | None = None   # power-2 with fit_ld: wall at I(0) = h1 - h2 >= this
                                 # (see LD_I0_WALL); None: no limit beyond the h box

    def __post_init__(self):
        if self.fit_ld is True:
            self.fit_ld = "shared"
        if self.fit_ld not in (False, "shared", "per_star"):
            raise ValueError(f"fit_ld must be False, True, 'shared' or 'per_star', not {self.fit_ld!r}")
        if self.ld_law not in model.LD_LAWS:
            raise ValueError(f"ld_law must be one of {model.LD_LAWS}")

    def l3_set_bounds(self, crowdsap):
        """(lower, upper) bounds of a per-set l3: lower = max(CROWDSAP - 1 -
        L3_SET_SLACK, L3_SET_LOWER_FLOOR) when CROWDSAP is known, else
        L3_RANGE[0]."""
        lo = L3_RANGE[0]
        if crowdsap is not None and np.isfinite(crowdsap):
            lo = max(float(crowdsap) - 1.0 - L3_SET_SLACK, L3_SET_LOWER_FLOOR)
        return lo, L3_RANGE[1]

    def l3_set_sigma_for(self, crowdsap):
        """Prior width of a per-set l3: max(l3_set_sigma, 0.1 (1 - CROWDSAP))."""
        if crowdsap is not None and np.isfinite(crowdsap):
            return max(self.l3_set_sigma, L3_SET_SIGMA_CROWD * (1.0 - float(crowdsap)))
        return self.l3_set_sigma

    def ld_names(self, band):
        """Names of the free limb-darkening parameters of this band."""
        if not self.fit_ld:
            return []
        if self.fit_ld == "shared":
            return [f"q1_{band}", f"q2_{band}"] if self.ld_law == "quad" else [f"h1_{band}", f"h2_{band}"]
        c = ("u1", "u2") if self.ld_law == "quad" else ("h1", "h2")
        return [f"{c[0]}a_{band}", f"{c[1]}a_{band}", f"{c[0]}b_{band}", f"{c[1]}b_{band}"]

    def ld_prior_space(self, ld):
        """Native coefficients -> the space the priors live in ((u1, u2) or (h1, h2))."""
        return tuple(ld) if self.ld_law == "quad" else ldmod.power2_to_h(*ld)

    def ld_start(self, band):
        """Starting values of the free LD parameters, from ld1, ld2."""
        if not self.fit_ld:
            return {}
        names = self.ld_names(band)
        if self.fit_ld == "shared":
            mid = 0.5 * (np.asarray(self.ld1, float) + np.asarray(self.ld2, float))
            v = (quadratic_to_kipping(*mid) if self.ld_law == "quad"
                 else ldmod.power2_to_h(*mid))
            v = np.clip(v, 0.01, 0.99)
        else:
            v = [*self.ld_prior_space(self.ld1), *self.ld_prior_space(self.ld2)]
        return {n: float(x) for n, x in zip(names, v)}


@dataclass
class EBFitter:
    phot: list
    rv: RVSet | None
    bands: dict                         # band -> BandSettings
    gaussian_priors: dict = field(default_factory=dict)   # name -> (mu, sigma)
    rv_allow_swaps: bool = True   # Gaia sometimes swaps the two stars' RV labels
    rv_outliers: bool = True      # mixture model for outlying RV measurements (f_out_rv)
    rv_outlier_sigma: float | None = None   # km/s; None: from the data (see below)
    marginalise_baselines: bool = False     # add -1/2 log det of each baseline's normal matrix
    light_ratio_prior: object | None = None  # lightratio.LightRatioPrior: Gaussian prior on the
                                             # band's mean -2.5 log10(J k^2) around the value the
                                             # empirical relation predicts from the current masses

    def __post_init__(self):
        bands = sorted({p.band for p in self.phot})
        self.bands_present = bands
        names = ["P", "t0", "secosw", "sesinw", "cosi", "rsum", "k"]
        nsets = {b: sum(s.band == b for s in self.phot) for b in bands}
        self._jset = {b for b in bands if self.bands[b].j_per_set and nsets[b] > 1}
        for b in bands:
            if b in self._jset:
                names += [f"J_{s.name}" for s in self.phot if s.band == b]
            else:
                names += [f"J_{b}"]
        names += [f"l3_{b}" for b in bands if self.bands[b].fit_l3]
        self._l3_sets = {}      # l3_<set> -> PhotSet, for the per-set bounds and prior
        for b in bands:
            if self.bands[b].l3_per_set:
                self._l3_sets.update({f"l3_{s.name}": s for s in self.phot if s.band == b})
                names += [f"l3_{s.name}" for s in self.phot if s.band == b]
        for b in bands:
            names += self.bands[b].ld_names(b)
        for p in self.phot:
            if not p.windowed:
                names += [f"norm_{p.name}"]
            if p.fit_jitter:
                names += [f"lnjit_{p.name}"]
        names += ["K1", "K2", "gamma"]
        if self.rv is not None:
            names += ["lnjit_rv"]
            if self.rv_outliers:
                names += ["f_out_rv"]
        if len(set(names)) != len(names):
            raise ValueError("parameter names clash: give data sets names distinct from the bands")
        self.names = names
        self.idx = {n: i for i, n in enumerate(names)}
        if self.rv is None and not {"K1", "K2"} <= set(self.gaussian_priors):
            raise ValueError("Need epoch RVs or Gaussian priors on K1 and K2 "
                             "(e.g. from the Gaia orbit solution) to get masses.")
        self._prepare()

    # ------------------------------------------------------------------ setup
    def _prepare(self):
        """Per-band concatenated times (the eclipse losses are computed once
        per band and cached) and per-set window bookkeeping."""
        self._band_t, self._band_exp, self._slices = {}, {}, {}
        for b in sorted({p.band for p in self.phot}):
            sets = [s for s in self.phot if s.band == b]
            n = np.cumsum([0] + [len(s.t) for s in sets])
            self._band_t[b] = np.concatenate([np.asarray(s.t, float) for s in sets])
            if any(s.nsub > 1 and s.texp > 0 for s in sets):    # exposure-time integration
                self._band_exp[b] = (
                    np.concatenate([np.full(len(s.t), float(s.texp)) for s in sets]),
                    np.concatenate([np.full(len(s.t), max(int(s.nsub), 1)) for s in sets]))
            for s, i0, i1 in zip(sets, n[:-1], n[1:]):
                self._slices[s.name] = slice(i0, i1)
        self._win = {}
        for s in self.phot:
            if not s.windowed:
                continue
            deg = int(self.bands[s.band].baseline_deg)
            win = np.asarray(s.win, int)
            iw = np.flatnonzero(win >= 0)
            _, wid = np.unique(win[iw], return_inverse=True)
            x = np.asarray(s.xwin, float)[iw]
            self._win[s.name] = dict(
                iw=iw, io=np.flatnonzero(win < 0), wid=wid, nw=int(wid.max()) + 1, deg=deg,
                xp=np.vstack([x**j for j in range(2 * deg + 1)]),
                hank=np.add.outer(np.arange(deg + 1), np.arange(deg + 1)))
        self._cache = {}

    def __getstate__(self):          # don't ship cached model arrays to worker processes
        d = dict(self.__dict__)
        d["_cache"] = {}
        return d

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

    def ld_coeffs(self, p, band):
        """(ld1, ld2): each star's coefficients of the band's law."""
        b = self.bands[band]
        if not b.fit_ld:
            return tuple(b.ld1), tuple(b.ld2)
        v = [p[n] for n in b.ld_names(band)]
        if b.fit_ld == "shared":
            ld = (kipping_to_quadratic(*v) if b.ld_law == "quad"
                  else ldmod.h_to_power2(*v))
            return ld, ld
        if b.ld_law == "quad":
            return (v[0], v[1]), (v[2], v[3])
        return ldmod.h_to_power2(v[0], v[1]), ldmod.h_to_power2(v[2], v[3])

    def surface_brightness_ratio(self, p, s):
        return p[f"J_{s.name}"] if s.band in self._jset else p[f"J_{s.band}"]

    def gaia_l3(self, s):
        """(l3_gaia, l3_gaia_sigma, l3_gaia_weight) of set s if its band uses
        the Gaia-based third light (l3_from_gaia) and s has one, else None."""
        if self.bands[s.band].l3_from_gaia and np.isfinite(s.l3_gaia):
            w = float(s.l3_gaia_weight) if np.isfinite(s.l3_gaia_weight) else 1.0
            return float(s.l3_gaia), float(s.l3_gaia_sigma), w
        return None

    def third_light(self, p, s):
        b = self.bands[s.band]
        if b.l3_per_set:
            return p[f"l3_{s.name}"]
        base = p[f"l3_{s.band}"] if b.fit_l3 else b.l3
        g = self.gaia_l3(s)
        return g[0] + g[2] * base if g is not None else base

    def l3_set_prior(self, p, s):
        """(centre, width) of the Gaussian prior on a per-set l3_<set>: around
        the band value (l3_<band> if fitted, else the fixed l3) with width
        l3_set_sigma_for(CROWDSAP); with a Gaia-based l3, around l3_gaia +
        w x the band value (the common offset, w = l3_gaia_weight) with width
        l3_gaia_sigma: the independent part only, also when the offset is
        fixed (the common error is never folded into the per-set widths)."""
        b = self.bands[s.band]
        centre = p.get(f"l3_{s.band}", b.l3) if b.fit_l3 else b.l3
        g = self.gaia_l3(s)
        if g is None:
            return centre, b.l3_set_sigma_for(s.crowdsap)
        return g[0] + g[2] * centre, g[1]

    def _losses(self, p, band, t=None, texp=0.0, nsub=1):
        """(loss1, loss2) for all points of the band (cached on the geometry
        and limb darkening: J, l3, normalisations, baselines and jitters
        don't change them), or at times t (not cached), each averaged over
        its exposure (PhotSet.texp, nsub; for times t: texp, nsub)."""
        e, omega, inc, r1, r2 = self.orbit(p)
        ld1, ld2 = self.ld_coeffs(p, band)
        args = (p["P"], p["t0"], e, omega, inc, r1, r2, tuple(ld1), tuple(ld2))
        law = self.bands[band].ld_law
        if t is not None:
            return model.eclipse_losses_integrated(np.atleast_1d(np.asarray(t, float)), texp, nsub,
                                                   *args, law=law)
        key = tuple(float(x) for x in (*args[:7], *args[7], *args[8]))
        hit = self._cache.get(band)
        if hit is None or hit[0] != key:
            if band in self._band_exp:
                ls = model.eclipse_losses_integrated(self._band_t[band], *self._band_exp[band],
                                                     *args, law=law)
            else:
                ls = model.eclipse_losses(self._band_t[band], *args, law=law)
            hit = (key, *ls)
            self._cache[band] = hit
        return hit[1], hit[2]

    def eclipse_model(self, p, s, t=None):
        """Normalised eclipse model (with third light; no normalisation or
        baseline) at the set's own times, or at times t (averaged over the
        set's exposure time, like its data)."""
        l1, l2 = self._losses(p, s.band, t, s.texp, s.nsub)
        if t is None:
            sl = self._slices[s.name]
            l1, l2 = l1[sl], l2[sl]
        return model.combine_flux(l1, l2, p["k"], self.surface_brightness_ratio(p, s),
                                  self.third_light(p, s))

    def _baseline(self, p, s, m0):
        """Multiplicative baseline at each point of the set (model = base * m0),
        the per-point variance, and sum of log det of the baselines' normal
        matrices (for marginalise_baselines; 0 for plain sets).

        Plain sets: base = norm_<set>. Windowed sets: in each eclipse window
        the polynomial sum_j c_j x^j (x = PhotSet.xwin) with c the weighted
        least-squares solution for flux ~ m0 * poly, computed for all windows
        at once from bincount sums; outside windows (if a set has such
        points: eclipse_window_sets no longer keeps any) one weighted
        least-squares constant."""
        var = s.err**2 + np.exp(2 * p[f"lnjit_{s.name}"]) if s.fit_jitter else s.err**2
        W = self._win.get(s.name)
        if W is None:
            return np.full_like(m0, p[f"norm_{s.name}"]), var, 0.0
        f = s.flux
        base = np.empty_like(m0)
        logdet = 0.0
        io = W["io"]
        if io.size:
            w, m = 1 / var[io], m0[io]
            smm = np.sum(w * m * m)
            base[io] = np.sum(w * m * f[io]) / smm
            if self.marginalise_baselines:
                logdet += np.log(smm)
        iw, wid, nw, deg, xp = W["iw"], W["wid"], W["nw"], W["deg"], W["xp"]
        w, m, fw = 1 / var[iw], m0[iw], f[iw]
        wmm, wmf = w * m * m, w * m * fw
        S = np.stack([np.bincount(wid, wmm * xp[j], nw) for j in range(2 * deg + 1)], axis=1)
        R = np.stack([np.bincount(wid, wmf * xp[j], nw) for j in range(deg + 1)], axis=1)
        N = S[:, W["hank"]]                                   # (nw, deg+1, deg+1)
        c = np.linalg.solve(N, R[..., None])[..., 0]          # (nw, deg+1)
        base[iw] = np.einsum("ij,ji->i", c[wid], xp[:deg + 1])
        if self.marginalise_baselines:
            logdet += float(np.sum(np.linalg.slogdet(N)[1]))
        return base, var, logdet

    def components(self, p, s):
        """(m0, base): the set's eclipse model and multiplicative baseline at
        its own times; the full model is base * m0 and the data divided by
        base are directly comparable with m0."""
        m0 = self.eclipse_model(p, s)
        return m0, self._baseline(p, s, m0)[0]

    def norm(self, p, s):
        """Overall normalisation of the set: norm_<set>, or for windowed sets
        the profiled out-of-window constant (1 if there are no such points)."""
        if not s.windowed:
            return p[f"norm_{s.name}"]
        m0, base = self.components(p, s)
        io = self._win[s.name]["io"]
        return float(base[io[0]]) if io.size else 1.0

    def model_flux(self, p, pset, t=None):
        """Model flux at the set's own points (with the eclipse-window baselines),
        or norm * eclipse model at times t."""
        if t is None:
            m0, base = self.components(p, pset)
            return base * m0
        return self.norm(p, pset) * self.eclipse_model(p, pset, t)

    def model_rv(self, p, t):
        e, omega, *_ = self.orbit(p)
        return model.radial_velocities(t, p["P"], p["t0"], e, omega,
                                       p["K1"], p["K2"], p["gamma"])

    # ------------------------------------------------------------- posterior
    def l3_bounds(self, name):
        """Hard bounds of the third-light parameter `name` (l3_<band> or l3_<set>)."""
        ps = self._l3_sets.get(name)
        return L3_RANGE if ps is None else self.bands[ps.band].l3_set_bounds(ps.crowdsap)

    def _in_bounds(self, p):
        e = p["secosw"] ** 2 + p["sesinw"] ** 2
        if not (0 <= e < E_MAX and 0 <= p["cosi"] < 1 and 0 < p["rsum"] < 0.8
                and 0.1 < p["k"] < 10 and p["P"] > 0
                and p["K1"] > 0 and p["K2"] > 0):
            return False
        for n, v in p.items():
            if n.startswith("J_") and not 0 < v < 20:
                return False
            if n.startswith("lnjit") and not -15 < v < 5:
                return False
            if n.startswith("l3_"):
                lo3, hi3 = self.l3_bounds(n)
                if not lo3 < v < hi3:
                    return False
            if n[:3] in ("q1_", "q2_", "h1_", "h1a", "h1b") and not 0 < v < 1:
                return False
            if n[:3] in ("h2_", "h2a", "h2b") and not 0 < v < H2_MAX:
                return False
        if "f_out_rv" in p and not 0 <= p["f_out_rv"] < F_OUT_RV_MAX:
            return False
        for b, s in self.bands.items():
            if s.fit_ld == "per_star" and s.ld_law == "quad":
                for st in "ab":   # Kipping (2013) physical region: I > 0, dI/dmu > 0
                    u1, u2 = p[f"u1{st}_{b}"], p[f"u2{st}_{b}"]
                    if not (u1 > 0 and u1 + u2 < 1 and u1 + 2 * u2 > 0):
                        return False
            if s.fit_ld and s.ld_law == "power2" and b in self.bands_present:
                for c, alpha in self.ld_coeffs(p, b):   # must map to a valid power-2 law
                    if not power2_valid(c, alpha):
                        return False
        return True

    def prior_terms(self, p):
        """Gaussian prior terms as (residual, parameter) pairs: the log prior
        is -1/2 sum residual^2 inside the hard bounds. The parameter is the
        one the residual belongs to (for the least-squares Jacobian)."""
        out = []
        for b, s in self.bands.items():
            if s.fit_l3 and f"l3_{b}" in p:
                out.append(((p[f"l3_{b}"] - s.l3) / s.l3_sigma, f"l3_{b}"))
            if s.l3_per_set:
                for ps in self.phot:
                    if ps.band == b:
                        n = f"l3_{ps.name}"
                        centre, sig = self.l3_set_prior(p, ps)
                        out.append(((p[n] - centre) / sig, n))
            if s.fit_ld and s.ld_prior_sigma is not None:
                names = s.ld_names(b)
                c1, c2 = s.ld_prior_space(s.ld1), s.ld_prior_space(s.ld2)
                sig = s.ld_prior_sigma
                if s.fit_ld == "per_star":
                    vals, cen = [p[n] for n in names], [*c1, *c2]
                    sig = (*sig, *sig)
                    owners = names
                else:
                    ld = self.ld_coeffs(p, b)[0]
                    vals = s.ld_prior_space(ld)
                    cen = 0.5 * (np.asarray(c1) + np.asarray(c2))
                    owners = names
                for v, c, sg, n in zip(vals, cen, sig, owners):
                    out.append(((v - c) / sg, n))
            if s.fit_ld and s.ld_law == "power2" and s.ld_i0_min is not None:
                # one term per law, always present (the residual vector has a fixed length)
                names = s.ld_names(b)
                pairs = [names] if s.fit_ld == "shared" else [names[:2], names[2:]]
                for n1, n2 in pairs:
                    i0 = p[n1] - p[n2]
                    out.append((max(0.0, s.ld_i0_min - i0) / LD_I0_WALL, n2))
        for n, (mu, sig) in self.gaussian_priors.items():
            out.append(((p[n] - mu) / sig, n))
        if self.light_ratio_prior is not None:
            r = self.light_ratio_residual(p)
            if r is not None:
                out.append((r, "k"))
        return out

    def light_ratio_sets(self):
        """Sets of the band of the light-ratio prior (none without the prior)."""
        lr = self.light_ratio_prior
        return [] if lr is None else [s for s in self.phot if s.band == lr.band]

    def light_ratio_residual(self, p):
        """(Dm_fit - Dm_pred) / sigma of the light-ratio prior: Dm_fit the mean
        over the band's sets of -2.5 log10(J_set k^2), Dm_pred from the masses
        of the current K1, K2, P, e, i (ebfit.lightratio). None if the band has
        no data here (e.g. a jackknife subset without it)."""
        lr = self.light_ratio_prior
        sets = self.light_ratio_sets()
        if not sets:
            return None
        from .physics import masses
        e = p["secosw"] ** 2 + p["sesinw"] ** 2
        m1, m2 = masses(p["P"], e, np.arccos(p["cosi"]), p["K1"], p["K2"])
        js = {}
        for s in sets:              # one entry per distinct J parameter (shared J counted once)
            n = f"J_{s.name}" if s.band in self._jset else f"J_{s.band}"
            js[n] = p[n]
        dm_fit = float(np.mean([-2.5 * np.log10(v * p["k"] ** 2) for v in js.values()]))
        dm_pred = float(lr.predict(float(m1), float(m2)))
        return (dm_fit - dm_pred) / lr.sigma

    def _shared_prior_params(self):
        """Set-owned parameters that also enter a prior term shared between sets
        (the J_<set> of the light-ratio prior): the least-squares Jacobian must
        step them one at a time, not grouped by kind."""
        out = set()
        for s in self.light_ratio_sets():
            out.add(f"J_{s.name}")
        return out

    def log_prior(self, p):
        if not self._in_bounds(p):
            return -np.inf
        return -0.5 * sum(r * r for r, _ in self.prior_terms(p))

    @staticmethod
    def _gauss(resid, err, lnjit):
        var = err**2 + np.exp(2 * lnjit)
        return -0.5 * np.sum(resid**2 / var + np.log(2 * np.pi * var))

    def set_log_likelihood(self, p, s):
        m0 = self.eclipse_model(p, s)
        base, var, logdet = self._baseline(p, s, m0)
        r = s.flux - base * m0
        return -0.5 * (np.sum(r * r / var + np.log(2 * np.pi * var)) + logdet)

    def phot_residuals(self, p, s):
        """(data - model) / sigma for one set, jitter included."""
        m0 = self.eclipse_model(p, s)
        base, var, _ = self._baseline(p, s, m0)
        return (s.flux - base * m0) / np.sqrt(var)

    def log_likelihood(self, p):
        ll = 0.0
        for s in self.phot:
            ll += self.set_log_likelihood(p, s)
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

    def rv_pseudo_residuals(self, p):
        """One non-negative number per RV epoch whose squares sum to
        -2 x the RV log likelihood + a constant (fixed jitter and f_out_rv):
        sqrt(2 (U - L)) with L the epoch's log likelihood and U its upper bound
        (every measurement at zero residual). For the least-squares optimiser."""
        same, swap, _ = self._rv_terms(p)
        L = self._epoch_sum(same)
        if self.rv_allow_swaps:
            L = np.logaddexp(L, self._epoch_sum(swap)) - np.log(2)
        rv = self.rv
        obs, err = np.c_[rv.rv1, rv.rv2], np.c_[rv.err1, rv.err2]
        u = self._gauss_each(np.zeros_like(obs), err, p["lnjit_rv"])
        if self.rv_outliers:
            f = p["f_out_rv"]
            centre, sig = self.rv_outlier_distribution()
            lout = self._gauss_each(obs - centre, np.sqrt(err**2 + sig**2), -np.inf)
            with np.errstate(invalid="ignore"):     # missing RVs stay NaN
                u = np.logaddexp(np.log1p(-f) + u, (np.log(f) if f > 0 else -np.inf) + lout)
        U = self._epoch_sum(np.where(np.isfinite(obs), u, np.nan))
        return np.sqrt(np.maximum(2 * (U - L), 0.0))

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

    def _noise_names(self):
        return [n for n in self.names if n.startswith("lnjit") or n == "f_out_rv"]

    def param_bounds(self):
        """Box bounds matching the hard limits of the prior (for least_squares)."""
        inf = np.inf
        lo, hi = np.full(len(self.names), -inf), np.full(len(self.names), inf)
        se = np.sqrt(E_MAX)
        fixed = dict(P=(0, inf), secosw=(-se, se), sesinw=(-se, se), cosi=(0, 1), rsum=(0, 0.8),
                     k=(0.1, 10), K1=(0, inf), K2=(0, inf), f_out_rv=(0, F_OUT_RV_MAX))
        for i, n in enumerate(self.names):
            if n in fixed:
                lo[i], hi[i] = fixed[n]
            elif n.startswith("J_"):
                lo[i], hi[i] = 0, 20
            elif n.startswith("lnjit"):
                lo[i], hi[i] = -15, 5
            elif n.startswith("l3_"):
                lo[i], hi[i] = self.l3_bounds(n)
            elif n[:3] in ("q1_", "q2_", "h1_", "h1a", "h1b"):
                lo[i], hi[i] = 0, 1
            elif n[:3] in ("h2_", "h2a", "h2b"):
                lo[i], hi[i] = 0, H2_MAX
            elif n[:3] in ("u1a", "u1b"):
                lo[i], hi[i] = 0, 2
            elif n[:3] in ("u2a", "u2b"):
                lo[i], hi[i] = -1, 1
        return lo, hi

    def _fd_steps(self):
        return 1e-3 * self.default_scales()

    def _owner(self):
        """Data set each parameter belongs to (None for global parameters)."""
        own = {}
        for s in self.phot:
            for pre in ("J_", "l3_", "norm_", "lnjit_"):
                if pre + s.name in self.idx:
                    own[pre + s.name] = s.name
        return own

    def residual_vector(self, theta):
        """Whitened residuals (fixed jitters), RV pseudo-residuals and prior
        residuals, laid out as [set 0, set 1, ..., RV epochs, priors]: the sum
        of squares is -2 log posterior + const at fixed lnjit_*/f_out_rv,
        except for the baseline log-det term (marginalise_baselines)."""
        p = self.unpack(theta)
        e = p["secosw"] ** 2 + p["sesinw"] ** 2
        if e >= E_MAX:              # outside the box's corner: project back
            sc = np.sqrt(0.999 * E_MAX / e)
            p["secosw"] *= sc
            p["sesinw"] *= sc
        parts = [self.phot_residuals(p, s) for s in self.phot]
        if self.rv is not None:
            parts.append(self.rv_pseudo_residuals(p))
        parts.append(np.array([r for r, _ in self.prior_terms(p)], float))
        return np.concatenate(parts)

    def _row_map(self, theta):
        """Rows of the residual vector each set-owned parameter can change."""
        p = self.unpack(theta)
        n = np.cumsum([0] + [len(s.t) for s in self.phot])
        rows = {s.name: np.arange(a, b) for s, a, b in zip(self.phot, n[:-1], n[1:])}
        off = n[-1] + (len(self.rv.t) if self.rv is not None else 0)
        prior_rows = {}
        for i, (_, name) in enumerate(self.prior_terms(p)):
            prior_rows.setdefault(name, []).append(off + i)
        return rows, prior_rows

    def _lsq_pass(self, theta, free, verbose=False, max_nfev=200, pool=None):
        """least_squares (trust region) over the parameters `free` (indices),
        everything else held, variables scaled by default_scales (the
        Jacobian-based scaling, x_scale="jac", stalled on misspecified models).
        Finite-difference Jacobian with column grouping:
        parameters owned by different data sets (J_<set>, l3_<set>, norm_<set>)
        touch disjoint rows, so all of one kind are stepped together; with the
        eclipse losses cached on the geometry those evaluations are cheap.
        pool: optional _JacobianPool over which the independent column
        evaluations of the Jacobian are spread; the result is identical."""
        theta = np.array(theta, float)
        lo, hi = self.param_bounds()
        lo, hi = lo[free], hi[free]
        span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
        eps = 1e-9 * span
        x0 = np.clip(theta[free], lo + eps, hi - eps)
        steps = self._fd_steps()[free]
        own = self._owner()
        shared = self._shared_prior_params()
        names = [self.names[i] for i in free]
        groups = {}
        for j, n in enumerate(names):
            key = ("set", n.split("_", 1)[0]) if n in own and n not in shared else ("glob", j)
            groups.setdefault(key, []).append(j)
        rows, prior_rows = self._row_map(theta)

        def full(x):
            th = theta.copy()
            th[free] = x
            return th

        last = [None, None]     # least_squares evaluates fun(x) just before jac(x): reuse it

        def fun(x):
            f = self.residual_vector(full(x))
            last[0], last[1] = x.copy(), f
            return f

        def jac(x):
            if last[0] is not None and np.array_equal(last[0], x):
                f0 = last[1]
            else:
                f0 = fun(x)
            # plan: every evaluation the columns need, as (parameter vector, ...) tasks
            tasks, plan = [], []
            for key, cols in groups.items():
                h = steps[cols]
                if key[0] == "glob" and lo[cols[0]] < x[cols[0]] - h[0] and x[cols[0]] + h[0] < hi[cols[0]]:
                    # central differences: forward ones were not accurate enough for
                    # strongly curved directions (P over a long baseline), which
                    # stalled the solver on misspecified models
                    xp, xm = x.copy(), x.copy()
                    xp[cols[0]] += h[0]
                    xm[cols[0]] -= h[0]
                    plan.append((key, cols, h, len(tasks), True))
                    tasks += [full(xp), full(xm)]
                    continue
                h = np.where(x[cols] + h < hi[cols], h, -h)     # stay inside the box
                xs = x.copy()
                xs[cols] += h
                plan.append((key, cols, h, len(tasks), False))
                tasks.append(full(xs))
            if pool is not None and len(tasks) > 1:
                out = pool.map(tasks)
            else:
                out = [self.residual_vector(t) for t in tasks]
            Jm = np.zeros((f0.size, x.size))
            for key, cols, h, k, central in plan:
                if central:
                    Jm[:, cols[0]] = (out[k] - out[k + 1]) / (2 * h[0])
                    continue
                d = out[k] - f0
                if key[0] == "glob":
                    Jm[:, cols[0]] = d / h[0]
                else:
                    for c, hc in zip(cols, h):
                        r = np.r_[rows[own[names[c]]], prior_rows.get(names[c], [])].astype(int)
                        Jm[r, c] = d[r] / hc
            return Jm

        sol = least_squares(fun, x0, jac=lambda x: jac(x), bounds=(lo, hi), method="trf",
                            x_scale=self.default_scales()[free], xtol=1e-10, ftol=1e-10, gtol=1e-8,
                            max_nfev=max_nfev, verbose=0)
        if verbose:
            print(f"    least squares: {sol.nfev} evaluations, chi^2 {2 * sol.cost:.1f}, {sol.message}",
                  flush=True)
        return full(sol.x)

    def _update_noise(self, theta):
        """Each jitter (and f_out_rv) maximised in turn with all else held;
        cheap, since the eclipse model is cached."""
        theta = np.array(theta, float)
        p = self.unpack(theta)
        for s in self.phot:
            n = f"lnjit_{s.name}"
            if n not in p:          # jitter frozen (red-noise inflated errors)
                continue

            def nll(v, n=n, s=s):
                p[n] = v
                return -self.set_log_likelihood(p, s)
            p[n] = minimize_scalar(nll, bounds=(-15 + 1e-6, 5 - 1e-6), method="bounded",
                                   options=dict(xatol=1e-4)).x
        if self.rv is not None:
            for n, bnd in (("lnjit_rv", (-15 + 1e-6, 5 - 1e-6)),
                           ("f_out_rv", (0.0, F_OUT_RV_MAX - 1e-6)), ("lnjit_rv", (-15 + 1e-6, 5 - 1e-6))):
                if n not in p:
                    continue

                def nll(v, n=n):
                    p[n] = v
                    return -self.rv_log_likelihood(p) - 0.5 * sum(
                        r * r for r, m in self.prior_terms(p) if m == n)
                p[n] = minimize_scalar(nll, bounds=bnd, method="bounded", options=dict(xatol=1e-5)).x
        return np.array([p[n] for n in self.names], float)

    # Jacobian worker processes: None = automatic (auto_map_workers), 1 = serial.
    # A class attribute so that the driver scripts can set it once for every fitter
    # they build (the jackknife's sub-fitters included).
    map_workers = None
    map_workers_max = None     # cap on the automatic choice (None: MAP_WORKERS_MAX)
    mcmc_processes = None      # cap on the MCMC pool size (default: cpu_budget()), as above


    def optimise(self, theta0, max_rounds=8, tol=0.05, verbose=True, method="lsq", workers=None):
        """Maximum a posteriori estimate.

        method="lsq" (default): alternate (1) a trust-region least-squares fit
        of every parameter except the jitters and f_out_rv (held), on whitened
        residuals, RV pseudo-residuals and prior residuals (see
        residual_vector), and (2) 1-D maximisation of each jitter and f_out_rv;
        until the log posterior improves by less than `tol`. At a fixed point
        both blocks are at their conditional maxima, i.e. at the joint MAP.
        method="powell": repeated Powell passes on the log posterior (the old
        method; derivative-free but slow with many parameters).

        workers: processes sharing the finite-difference Jacobian of the lsq passes
        (default self.map_workers; None there: auto_map_workers). The results do
        not depend on it."""
        theta = np.array(theta0, float)

        def nlp(x):
            v = self.log_prob(x)
            return -v if np.isfinite(v) else 1e25

        last = -nlp(theta)
        if method == "powell":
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
        if method != "lsq":
            raise ValueError(f"unknown method {method!r}")
        noise = set(self._noise_names())
        free = np.array([i for i, n in enumerate(self.names) if n not in noise], int)
        best, best_lp = theta, last
        if workers is None:
            workers = self.map_workers
        if workers is None:
            workers = self.auto_map_workers(len(free))
        t_start = time.time()
        with _JacobianPool(self, workers) as pool:
            for i in range(max_rounds):
                theta = self._lsq_pass(theta, free, verbose, pool=pool if pool.pool is not None else None)
                theta = self._update_noise(theta)
                now = -nlp(theta)
                if verbose:   # one compact line per pass (the batch runner reads "[progress]")
                    print(f"[progress] MAP round {i + 1} of {max_rounds}: log posterior = {now:.2f}, "
                          f"{time.time() - t_start:.0f} s", flush=True)
                if now > best_lp:
                    best, best_lp = theta, now
                if now - last < tol:
                    break
                last = now
        return best

    def auto_map_workers(self, n_free):
        """Default number of Jacobian processes: 1 for small problems, where the
        pool start-up (about a second per worker, in parallel) and the pickling
        cost more than they save, else min(cap, cpu_budget()) with cap =
        map_workers_max (e.g. from the batch runner) or MAP_WORKERS_MAX, and
        cpu_budget() = floor(CPU_BUDGET_FRACTION x logical cores), so the
        machine stays usable."""
        npts = sum(len(s.t) for s in self.phot)
        if npts * n_free < MAP_PARALLEL_MIN_WORK:
            return 1
        cap = self.map_workers_max or MAP_WORKERS_MAX
        return max(1, min(cap, MAP_WORKERS_MAX, cpu_budget(), n_free))

    def default_scales(self):
        """Initial walker scatter for each parameter."""
        sc = {"P": 1e-6, "t0": 1e-4, "secosw": 1e-3, "sesinw": 1e-3, "cosi": 1e-3,
              "rsum": 1e-3, "k": 1e-3, "K1": 0.1, "K2": 0.1, "gamma": 0.1,
              "f_out_rv": 0.005}
        return np.array([sc.get(n, 1e-3) for n in self.names])

    def sample(self, theta0, nwalkers=None, nsteps=5000, progress=True, seed=42,
               processes=None, checkpoint=None, meta=None, converge=True, thin_by=1,
               min_steps=0, check_every=None):
        """Ensemble MCMC (emcee) started in a small ball around theta0.

        nsteps: maximum number of steps (with converge=False: exactly this many).
        checkpoint: path of an HDF5 file (emcee HDFBackend) the chain is written to
            as it runs. If it already holds a chain from a compatible run (same
            walkers, dimension, thin_by and `meta`, recorded in <checkpoint>.json),
            sampling resumes from its last state instead of starting again.
        converge: stop early once every parameter's autocorrelation time tau is
            < chain length / MCMC_CONVERGE_NTAU and tau changed by less than
            MCMC_CONVERGE_DTAU since the previous check (emcee's recommended test).
        thin_by: store every thin_by-th step only (keeps the file small for large
            ndim; tau and the chain are then in stored-step units).
        Returns (sampler, info) with info = dict(converged, steps, stored, resumed,
        tau, thin_by, history)."""
        import emcee
        ndim = len(theta0)
        nwalkers = nwalkers or max(4 * ndim, 32)
        backend, resumed = None, False
        if checkpoint is not None:
            backend, resumed = _open_checkpoint(checkpoint, nwalkers, ndim, thin_by,
                                                dict(meta or {}, names=list(self.names)))
        if resumed:
            p0 = None
            print(f"  MCMC: resuming from {checkpoint} at stored step {backend.iteration}", flush=True)
        else:
            rng = np.random.default_rng(seed)
            p0 = theta0 + self.default_scales() * rng.standard_normal((nwalkers, ndim))
            for i in range(nwalkers):                       # make sure all start valid
                while not np.isfinite(self.log_prob(p0[i])):
                    p0[i] = theta0 + self.default_scales() * rng.standard_normal(ndim)
        # differential-evolution moves mix better than the default stretch move along
        # the long, curved radius-inclination-ratio degeneracies of eclipse fits (emcee
        # docs); every move satisfies detailed balance, so the posterior is unchanged
        moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
        import multiprocessing as mp
        global _ACTIVE
        _ACTIVE = self
        # emcee evaluates half the walkers at a time, so more workers don't help; by
        # default at most cpu_budget() (85% of the logical cores) so the machine stays usable
        nproc = min(cpu_budget(), nwalkers // 2,
                    processes or self.mcmc_processes or 10**6)
        run = dict(max_steps=nsteps, progress=progress, converge=converge, thin_by=thin_by,
                   min_steps=min_steps, check_every=check_every)
        if nproc > 1:
            methods = mp.get_all_start_methods()
            if "fork" in methods:
                ctx, init = mp.get_context("fork"), dict(initializer=_ignore_sigint)
            else:   # Windows/macOS spawn: ship the fitter to each worker once
                ctx, init = mp.get_context("spawn"), dict(initializer=_set_active,
                                                          initargs=(self,))
            with _windowless_spawn(ctx):
                pool = ctx.Pool(nproc, **init)
            with pool:
                sampler = emcee.EnsembleSampler(nwalkers, ndim, _log_prob_active, pool=pool,
                                                moves=moves, backend=backend)
                info = run_chain(sampler, p0, **run)
        else:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, self.log_prob, moves=moves,
                                            backend=backend)
            info = run_chain(sampler, p0, **run)
        info["resumed"] = resumed
        return sampler, info


# MCMC convergence test (emcee docs, "Saving & monitoring progress"): the chain must
# be longer than MCMC_CONVERGE_NTAU autocorrelation times for EVERY parameter, and
# every tau estimate must have changed by less than MCMC_CONVERGE_DTAU (fractional)
# since the previous check. The emcee docs use 1%, but the tau estimator's own noise
# is a few per cent for ~50 parameters (a synthetic test sat at length/tau ~ 180 and
# never met 1%), so 5%: what makes the errors quotable is length >> tau.
MCMC_CONVERGE_NTAU = 50
MCMC_CONVERGE_DTAU = 0.05


def _open_checkpoint(path, nwalkers, ndim, thin_by, meta):
    """emcee HDFBackend at `path` plus a JSON sidecar describing the run. Returns
    (backend, resumed): resumed when the file already holds a chain from a run with
    the same shape, thin_by and meta; otherwise the file is reset (fresh chain)."""
    import json as _json
    import emcee
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    side = path.with_suffix(path.suffix + ".json")
    want = dict(meta, nwalkers=int(nwalkers), ndim=int(ndim), thin_by=int(thin_by))
    want = _json.loads(_json.dumps(want, default=str))          # normalise types
    backend = emcee.backends.HDFBackend(str(path), name="mcmc")
    resumed = False
    if path.exists() and side.exists():
        try:
            have = _json.loads(side.read_text())
            resumed = (have == want and backend.initialized and backend.iteration > 0
                       and backend.shape == (nwalkers, ndim))
        except Exception:  # noqa: BLE001 - unreadable sidecar or HDF5 file: start again
            resumed = False
    if not resumed:
        if path.exists() and side.exists():
            print(f"  MCMC: checkpoint {path.name} is from a different run setup; starting a fresh chain",
                  flush=True)
        backend.reset(nwalkers, ndim)
        side.write_text(_json.dumps(want, indent=1))
    return backend, resumed


def run_chain(sampler, p0, max_steps, progress=True, converge=True, thin_by=1,
              min_steps=0, check_every=None):
    """Run `sampler` (continuing its backend when p0 is None) until converged or
    max_steps total steps. Steps count real sampler steps; with thin_by > 1 only
    every thin_by-th is stored, and tau is in stored-step units. Prints a
    '[progress]' line at every check (batch logs) or uses tqdm on a terminal
    when converge=False. Returns dict(converged, steps, stored, tau, thin_by, history)."""
    thin_by = max(1, int(thin_by))
    max_stored = int(np.ceil(max_steps / thin_by))
    done = sampler.iteration                       # stored steps already in the backend
    if not converge:
        n = max(0, max_stored - done)
        if n:
            if p0 is None:
                p0 = sampler.get_last_sample()
            if progress and sys.stdout.isatty():
                sampler.run_mcmc(p0, n, thin_by=thin_by, progress=True)
            else:
                every = max(1, n // 50)
                t0 = time.time()
                for k, _ in enumerate(sampler.sample(p0, iterations=n, thin_by=thin_by,
                                                     store=True, progress=False), 1):
                    if progress and (k % every == 0 or k == n):
                        print(f"[progress] MCMC step {(done + k) * thin_by} of {max_stored * thin_by},"
                              f" {time.time() - t0:.0f} s", flush=True)
        return dict(converged=None, steps=int(sampler.iteration * thin_by),
                    stored=int(sampler.iteration), tau=None, thin_by=thin_by, history=[])
    check = max(1, int(check_every or max(100, max_stored // 100)))   # stored steps
    min_stored = int(np.ceil(min_steps / thin_by))
    old_tau, history, converged, tau = None, [], False, None
    t0 = time.time()
    state = p0
    while sampler.iteration < max_stored:
        n = min(check, max_stored - sampler.iteration)
        if state is None:                           # continue from the stored last state
            state = sampler.get_last_sample()
        for state in sampler.sample(state, iterations=n, thin_by=thin_by, store=True,
                                    progress=False):
            pass
        it = sampler.iteration
        tau = sampler.get_autocorr_time(tol=0)
        finite = np.all(np.isfinite(tau))
        ok_len = finite and bool(np.all(tau * MCMC_CONVERGE_NTAU < it))
        ok_stable = (finite and old_tau is not None and np.all(np.isfinite(old_tau))
                     and bool(np.all(np.abs(old_tau - tau) / tau < MCMC_CONVERGE_DTAU)))
        acc = float(np.mean(sampler.acceptance_fraction))
        dtau = (float(np.nanmax(np.abs(old_tau - tau) / tau))
                if old_tau is not None and finite else float("nan"))
        history.append(dict(stored=int(it), tau_max=float(np.nanmax(tau)), dtau=dtau, acc=acc))
        if progress:
            print(f"[progress] MCMC step {it * thin_by} of at most {max_stored * thin_by}:"
                  f" length/tau_max = {it / np.nanmax(tau):.1f} (need {MCMC_CONVERGE_NTAU}),"
                  f" tau change {dtau:.1%} (need < {MCMC_CONVERGE_DTAU:.0%}),"
                  f" acceptance {acc:.2f}, {time.time() - t0:.0f} s", flush=True)
        if ok_len and ok_stable and it >= min_stored:
            converged = True
            break
        old_tau = tau
    return dict(converged=converged, steps=int(sampler.iteration * thin_by),
                stored=int(sampler.iteration),
                tau=None if tau is None else [float(x) for x in tau],
                thin_by=thin_by, history=history)


_ACTIVE = None
_INIT_ERROR = None      # traceback of a failed worker initialisation (raised by the tasks)

# automatic Jacobian parallelism: use workers only above this many (data points x free
# parameters); at most this many processes
MAP_PARALLEL_MIN_WORK = 1_000_000
MAP_WORKERS_MAX = 16
# Automatic worker counts (MAP Jacobian, MCMC, and 07_batch.py's default --cores) use at
# most this fraction of the logical cores (floor), so total CPU stays below ~85%
CPU_BUDGET_FRACTION = 0.85


def cpu_budget(cores=None):
    """floor(CPU_BUDGET_FRACTION x logical cores), at least 1 (30 of 36)."""
    n = cores if cores is not None else (os.cpu_count() or 1)
    return max(1, int(CPU_BUDGET_FRACTION * n))
# Windows: start spawn workers with the base interpreter's pythonw.exe (no console, so
# no window pops up when the parent has none, e.g. under a batch runner or an IDE).
# Exceptions in tasks come back to the parent (with the worker's traceback), and a
# failed initialisation is re-raised by the first task (_INIT_ERROR), so nothing is
# lost by the missing stderr; print() in a worker goes nowhere.
WORKERS_PYTHONW = True
STALE_TEMP_S = 86400.0  # ebfit_*.pkl files older than this in the temp dir are leftovers
POOL_POLL_S = 0.5       # how often a waiting parent checks Ctrl-C and dead workers


def _ignore_sigint():
    """Workers ignore Ctrl-C: the parent handles it and terminates the pool."""
    import signal
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass


def _set_active(fitter):
    """Pool initializer for spawn-based MCMC workers (Windows)."""
    global _ACTIVE
    _ignore_sigint()
    _ACTIVE = fitter


def _load_active(path):
    """Pool initializer: load the fitter from a pickle file. An error is kept
    (_INIT_ERROR) and raised by the tasks, so that it reaches the parent."""
    import pickle
    global _ACTIVE, _INIT_ERROR
    _ignore_sigint()
    try:
        with open(path, "rb") as fh:
            _ACTIVE = pickle.load(fh)
    except BaseException:
        import traceback
        _INIT_ERROR = traceback.format_exc()


def _residual_active(theta):
    """Pool task of the parallel Jacobian: one residual evaluation."""
    if _INIT_ERROR is not None:
        raise RuntimeError("Jacobian worker failed to start:\n" + _INIT_ERROR)
    return _ACTIVE.residual_vector(theta)


def _pythonw():
    """Path of the base interpreter's pythonw.exe (Windows), or None."""
    if os.name != "nt":
        return None
    from pathlib import Path
    base = getattr(sys, "_base_executable", None) or sys.executable
    exe = Path(base).with_name("pythonw.exe")
    return str(exe) if exe.exists() else None


class _windowless_spawn:
    """While spawn workers are started (Windows, WORKERS_PYTHONW): use the base
    pythonw.exe, and in a venv set __PYVENV_LAUNCHER__ like multiprocessing
    does for python.exe, so the worker runs in the venv (the base interpreter
    directly, not the venv's redirector, so terminate() reaches the real
    process). Restored afterwards. A no-op for fork contexts and elsewhere."""

    def __init__(self, ctx):
        self.ctx, self.saved = ctx, None

    def __enter__(self):
        exe = _pythonw() if WORKERS_PYTHONW else None
        if exe is None or self.ctx.get_start_method() != "spawn":
            return self
        from multiprocessing import spawn
        self.saved = (spawn.get_executable(), os.environ.get("__PYVENV_LAUNCHER__"))
        self.ctx.set_executable(exe)
        base = getattr(sys, "_base_executable", sys.executable)
        if os.path.normcase(os.path.abspath(base)) != os.path.normcase(os.path.abspath(sys.executable)):
            os.environ["__PYVENV_LAUNCHER__"] = sys.executable
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            exe, launcher = self.saved
            self.ctx.set_executable(exe)
            if launcher is None:
                os.environ.pop("__PYVENV_LAUNCHER__", None)
            else:
                os.environ["__PYVENV_LAUNCHER__"] = launcher
        return False


def sweep_stale_temp(prefix="ebfit_", suffix=".pkl", age_s=STALE_TEMP_S, tmpdir=None):
    """Remove prefix*suffix files older than age_s from the temp directory
    (left behind by killed runs); returns how many were removed."""
    import tempfile
    from pathlib import Path
    now, n = time.time(), 0
    for f in Path(tmpdir or tempfile.gettempdir()).glob(f"{prefix}*{suffix}"):
        try:
            if now - f.stat().st_mtime > age_s:
                f.unlink()
                n += 1
        except OSError:
            pass
    return n


class _JacobianPool:
    """Context manager owning the (optional) worker pool of the finite-difference
    Jacobian. The fitter is shipped to each worker once (initializer, like the
    MCMC pool); tasks are parameter vectors. `.pool` is None when serial.
    map() waits in POOL_POLL_S steps, so Ctrl-C is handled promptly (the
    workers ignore it), and raises if a worker process dies (the pool would
    otherwise wait for its task forever)."""

    def __init__(self, fitter, workers):
        self.fitter, self.workers, self.pool, self._saved = fitter, int(workers or 1), None, None
        self._tmp = None
        self._pids = set()
        self._active_set = False

    def __enter__(self):
        try:
            self._start()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _start(self):
        global _ACTIVE
        if self.workers <= 1:
            return
        import multiprocessing as mp
        self._saved, _ACTIVE = _ACTIVE, self.fitter     # inherited by forked workers
        self._active_set = True
        if "fork" in mp.get_all_start_methods():
            ctx, init = mp.get_context("fork"), dict(initializer=_ignore_sigint)
        else:
            # spawn: the parent blocks while each child imports and reads its start-up
            # data, so shipping the fitter in initargs serialises the start-up of the
            # workers. Pass a temp file instead: the workers load it concurrently.
            import pickle
            import tempfile
            sweep_stale_temp()
            fd, self._tmp = tempfile.mkstemp(suffix=".pkl", prefix="ebfit_")
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(self.fitter, fh, protocol=pickle.HIGHEST_PROTOCOL)
            ctx, init = mp.get_context("spawn"), dict(initializer=_load_active,
                                                      initargs=(self._tmp,))
        main = sys.modules.get("__main__")
        hidden = {a: getattr(main, a) for a in ("__file__", "__spec__") if hasattr(main, a)}
        if ctx.get_start_method() == "spawn":   # workers need ebfit, not a re-import of the script
            for a in hidden:
                setattr(main, a, None) if a == "__spec__" else delattr(main, a)
        try:
            with _windowless_spawn(ctx):
                self.pool = ctx.Pool(self.workers, **init)
        finally:
            for a, v in hidden.items():
                setattr(main, a, v)
        self._pids = {p.pid for p in self.pool._pool}

    def _check_alive(self):
        procs = list(self.pool._pool)
        dead = [p for p in procs if p.exitcode is not None]
        if dead or {p.pid for p in procs} != self._pids:
            code = dead[0].exitcode if dead else "?"
            raise RuntimeError(f"a Jacobian worker process died (exit code {code}; the pool "
                               "is broken)")

    def map(self, tasks):
        """[residual_vector(t) for t in tasks], spread over the workers."""
        if self.pool is None:
            return [self.fitter.residual_vector(t) for t in tasks]
        import multiprocessing as mp
        res = self.pool.map_async(_residual_active, tasks, chunksize=1)
        while True:
            try:
                return res.get(timeout=POOL_POLL_S)
            except mp.TimeoutError:
                self._check_alive()

    def __exit__(self, *exc):
        global _ACTIVE
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
        if self._active_set:
            _ACTIVE = self._saved
            self._active_set = False
        if self._tmp:
            try:
                os.remove(self._tmp)
            except OSError:
                pass
            self._tmp = None
        return False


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
