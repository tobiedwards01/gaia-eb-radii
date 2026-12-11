"""Project settings. Edit this file rather than the code.

Anything marked VERIFY depends on the exact Gaia DR4 schema. Gaia DR4 came out
on 2 Dec 2026 and this pipeline was written without access to the archive, so
run scripts/00_explore_schema.py first and fix these if names differ.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# data/ (inputs); the environment variable EBFIT_DATA points it elsewhere (e.g. a git
# worktree reading the main checkout's downloads)
DATA = Path(os.environ["EBFIT_DATA"]) if os.environ.get("EBFIT_DATA") else ROOT / "data"
EPOCHS = DATA / "epochs"
# results/<source_id>/; the environment variable EBFIT_RESULTS redirects it (tests, scratch runs)
RESULTS = Path(os.environ["EBFIT_RESULTS"]) if os.environ.get("EBFIT_RESULTS") else ROOT / "results"

# ---------------------------------------------------------------- Gaia release
# "gaiadr4" for the new data. "gaiadr3" also works for testing the pipeline
# end to end (DR3 has epoch photometry but no epoch RVs, so masses then come
# from priors on the Gaia SB2 orbit instead of fitting RV epochs).
RELEASE = "gaiadr4"
DATALINK_RELEASE = {"gaiadr4": "Gaia DR4", "gaiadr3": "Gaia DR3"}[RELEASE]

# VERIFY: table names (DR3 names carried over is the working assumption)
TABLE_SOURCE = f"{RELEASE}.gaia_source"
TABLE_EB = f"{RELEASE}.vari_eclipsing_binary"
TABLE_ORBIT = f"{RELEASE}.nss_two_body_orbit"

# DataLink products (these names come from astroquery's own DR4 list)
RETRIEVAL_PHOT = "EPOCH_PHOTOMETRY"
RETRIEVAL_RV = "EPOCH_PARAMETERS_RVS_DOUBLE" if RELEASE == "gaiadr4" else None

# Gaia epoch times are "Gaia time" = BJD(TCB) - 2455197.5 (DR4 epochs span
# 1769-3652, i.e. Oct 2014 - Dec 2019, consistent with this zero point).
GAIA_TIME_ZERO_JD = 2455197.5

# Column overrides, used only if the automatic detection in ebfit/gaia_io.py
# fails. Map our names -> the archive's column names, e.g.
# RV_COLUMNS = {"time": "obs_time", "rv1": "radial_velocity_1", ...}
PHOT_COLUMNS = {}
RV_COLUMNS = {   # verified against the DR4 EPOCH_PARAMETERS_RVS_DOUBLE product, Dec 2026
    "time": "obs_time_rv",
    "rv1": "radial_velocity_primary", "rv1_err": "radial_velocity_primary_error",
    "rv2": "radial_velocity_secondary", "rv2_err": "radial_velocity_secondary_error",
}

# ---------------------------------------------------------------- sample cuts
# Default science case: low-mass (K/M dwarf) main-sequence double-lined EBs,
# where models are known to under-predict radii ("radius inflation").
SAMPLE = dict(
    gmag_max=14.0,             # RVS epoch RVs only exist for brighter stars
    parallax_over_error_min=10,
    bp_rp_min=1.2,             # ~K5 and later; set to 0 for all colours
    abs_g_min=4.0,             # rough cut to remove giants
    period_min=1.0,            # days; shorter are mostly contact (W UMa) binaries,
                               # which this spherical-star model cannot fit
    msini_max=2.0,             # Msun; larger minimum masses for these red dwarfs
                               # mean a spurious Gaia orbit solution
    ruwe_max=None,             # binaries often have high RUWE; leave off at first
    require_sb2=True,          # need K2 for both masses
    max_rows=5000,
)

# ---------------------------------------------------------------- fitting
# Limb-darkening law. "power2" (default): coefficients interpolated in the
# Claret & Southworth (2022, 2023) tables (ebfit/data, see ebfit/ld.py) at each
# star's Teff (from Gaia BP-RP and the surface-brightness ratio) and log g:
# first from the starting guess (RV pre-fit + random search), then
# recomputed at the MAP solution, and the MAP refitted once if any value
# moved by more than LD_REFRESH_SIGMA prior widths. Teff / log g outside the
# tables are clamped to the nearest grid point with a WARNING (recorded in
# summary.json). Fixed, or for the bands in LD_PRIOR_BANDS fitted per star
# with Gaussian priors of widths LD_PRIOR_SIGMA on Maxted's (2018) h1, h2
# (box 0 < h1 < 1, 0 < h2 < 1.5). "quad" uses LIMB_DARKENING below.
LD_LAW = "power2"
LD_TABLE = dict(atmosphere="PHOENIX-COND", method="M1")   # M dwarfs need PHOENIX (>= 2300 K)
LD_PRIOR_BANDS = ("TESS",)
# Prior widths on (h1, h2): a choice, wide enough to cover the spread between
# model atmospheres (PHOENIX M1/M2, ATLAS: ~0.01 in h1, ~0.02 in h2 for M
# dwarfs) and the offsets of tabulated from empirical values (Maxted 2018, 2023).
LD_PRIOR_SIGMA = (0.02, 0.05)
LD_REFRESH_SIGMA = 0.25
# Limb intensity I(0) = h1 - h2 of the fitted power-2 laws. summary.json
# (limb_darkening_fit) and the log WARN when a fitted h is > 3 prior widths
# from its table value or I(0) < LD_I0_MIN. With LD_I0_CONSTRAIN (or the
# driver flag --ld-i0-min) I(0) >= LD_I0_MIN is also imposed (a steep
# one-sided penalty, fit.LD_I0_WALL). Off by default: on CM Dra the LD ran
# away (I(0) ~ -0.35) because it was absorbing a wrong third light, and the
# limit alone neither moved k (0.964 -> 0.963, literature 0.945) nor fitted
# better (2 ln L lower by 214); freeing l3 fixed both. A runaway LD is a
# symptom to investigate, not something to clamp.
LD_I0_MIN = -0.05
LD_I0_CONSTRAIN = False
# Quadratic limb darkening (u1, u2) per band for (primary, secondary), used
# with LD_LAW = "quad" (and for the random-search starting guesses).
# PLACEHOLDERS: no quadratic tables are bundled.
LIMB_DARKENING = {
    "G":    ((0.55, 0.20), (0.60, 0.18)),
    "TESS": ((0.40, 0.25), (0.45, 0.22)),
}
THIRD_LIGHT = {"G": 0.0, "TESS": 0.0}   # TESS pixels are big: check contamination
# Per-data-set photometric parameters (TESS: one set per sector). Spots change
# the surface-brightness ratio from sector to sector (J_<set>), and the
# crowding correction differs between sectors (l3_<set>, Gaussian prior of
# width L3_SET_PRIOR_SIGMA around the band value).
J_PER_SET = {"TESS": True}
L3_PER_SET_BANDS = ()
L3_PER_SET = {}
L3_SET_PRIOR_SIGMA = 0.02
# Degree of the local baseline polynomial fitted (by linear least squares,
# inside the likelihood) to the raw TESS flux around each eclipse; 0: fit the
# detrended flux instead. Only the eclipse windows are fitted (the model has
# no out-of-eclipse variation, so points outside them carry no radius
# information).
BASELINE_DEG = 2
# Eclipse windows: all points within WINDOW_INFLATE x (r1 + r2) of
# conjunction (projected separation; --window-inflate). An eclipse is kept
# only with >= ECLIPSE_MIN_SIDE_FRACTION of a complete wing's out-of-eclipse
# points on each side (adapts to the cadence: ~10 points for 2-min data on
# CM Dra, 1 for 30-min FFIs; --min-side N fixes N instead). On CM Dra,
# baseline degree 1 vs 2 and windows 1.5-2x wider moved k by < 0.0013 and
# r1 + r2 by < 0.04%, and degree 2 fits far better (2 ln L higher by ~6000
# for 792 windows), so these defaults stay.
WINDOW_INFLATE = 2.0
ECLIPSE_MIN_SIDE_FRACTION = 0.5
# TESS crowding: SPOC subtracts (1 - CROWDSAP) of the aperture flux from
# PDCSAP as contamination; errors in that act as third light of either sign.
# A WARNING is printed (and CROWDSAP stored in summary.json, tess_crowding)
# when any sector has CROWDSAP below this.
CROWDSAP_WARN = 0.9
# ... and for such crowded targets fit TESS third light per sector (unless
# --l3-per-set is given): SPOC's contamination estimate differs from sector to
# sector. On 2054464556287815168 (CROWDSAP 0.53-0.63) per-sector l3 (-0.015 to
# -0.099) raised 2 ln L by ~10800 for 6 more parameters over one band l3.
L3_PER_SET_IF_CROWDED = True
# Physically based TESS third light (ebfit/contamination.py). Per sector, the
# true contamination C_true of the SPOC aperture is computed from the Gaia DR3
# neighbours (proper motions to the sector's mid-time, the APERTURE WCS and
# mask, TIC-8 T mags for the neighbours and the header TESSMAG for the target,
# a Gaussian PSF matched to FLFRCSAP), and l3_implied = CROWDSAP / (1 -
# C_true) - 1. It is ALWAYS computed as a diagnostic when the light-curve
# files are there (L3_GAIA_DIAGNOSTIC): summary.json 'tess_l3_gaia' holds the
# per-sector values, the fitted-minus-implied pulls and a tension summary.
# As a PRIOR on the fit it is off by default (L3_PRIOR_FROM_GAIA = False;
# driver --gaia-l3-prior / --no-gaia-l3-prior), except for crowded targets
# (median CROWDSAP < CROWDSAP_WARN, L3_GAIA_PRIOR_IF_CROWDED), where it
# carries real information. With the prior:
#   --fit-l3 TESS (default): l3_TESS is ONE common offset d (prior 0 +- the
#     shared error: T mags, PSF shape), acting on each sector with its own
#     sensitivity w_s (from the Monte Carlo: how far that sector's l3 moves
#     for a 1-sigma common error), plus per-sector l3_tess_s<N> with priors
#     l3_implied + w_s d +- the independent rest (pointing, field-dependent
#     PSF); the common error is never folded into the per-sector widths.
#   --fit-l3 with no bands: l3 fixed at l3_implied per sector (no free l3).
# Floors (unmodelled: SPOC background errors, sources below Gaia's limit, the
# PRF's far wings): L3_GAIA_SIGMA_FLOOR on the common width,
# L3_GAIA_SET_SIGMA_FLOOR per sector. --require-gaia-l3 (batch runs) fails
# instead of falling back when the Gaia l3 cannot be computed.
# CM Dra: C_true 1.7-2.6% (the white dwarf ~1.5-2%, a G 17 background star
# 0.4%) vs SPOC's 2.5-3.2%, so l3_implied -0.001 to -0.011.
L3_GAIA_DIAGNOSTIC = True
L3_PRIOR_FROM_GAIA = False
L3_GAIA_PRIOR_IF_CROWDED = True
L3_GAIA_SEARCH_ARCMIN = 2.5
L3_GAIA_TIMEOUT_S = 60.0
L3_GAIA_SIGMA_FLOOR = 0.005       # common offset's width
L3_GAIA_SET_SIGMA_FLOOR = 0.01    # per sector
L3_GAIA_CACHE_DIR = DATA          # gaia_neighbours_<id>_r<radius>_cache.csv (gitignored)
# ... and with that prior (and --fit-l3 TESS) TESS third light is fitted per
# sector by default: CROWDSAP and the aperture change from sector to sector
# and so does l3_implied (CM Dra: -0.001 to -0.011), while the common offset
# carries the shared error once, so 25 sectors do not average it down.
L3_PER_SET_WITH_GAIA_PRIOR = True
# The MCMC samples the posterior marginalised over those baseline
# coefficients (exact Gaussian integral, flat priors); the MAP fit profiles them.
MARGINALISE_BASELINES_MCMC = True
# Exposure-time smearing: the light-curve model is averaged over each exposure
# (TESS: the cadence, from the median time step per sector) with
# EXPOSURE_SUBSAMPLES_PER_120S sub-samples per 120 s (at least 2), and not at
# all for exposures up to EXPOSURE_UNSMEARED_MAX_S (TESS 20-s data, Gaia).
# Without it, 2-min data bias r1, r2 by ~+0.06%.
EXPOSURE_SUBSAMPLES_PER_120S = 5
EXPOSURE_UNSMEARED_MAX_S = 20.0
# scripts/06_sector_jackknife.py: TESS sectors are grouped by observing season
# (split at gaps longer than JACKKNIFE_GAP_DAYS) if that gives 3-8 groups,
# else into JACKKNIFE_GROUPS contiguous groups.
JACKKNIFE_GAP_DAYS = 75.0
JACKKNIFE_GROUPS = 4
# Bands freed with --fit-l3 get a Gaussian prior on l3: mean THIRD_LIGHT[band],
# this sigma (hard bounds fit.L3_RANGE). PDCSAP is crowding-corrected, so l3 ~ 0
# on average, but SPOC's correction removes (1 - CROWDSAP) of the aperture flux
# and its errors leave an l3 of either sign: negative = over-subtracted. Widen
# the prior only for a known, uncorrected contaminant.
THIRD_LIGHT_PRIOR_SIGMA = 0.05
# Bands whose third light is fitted by default (--fit-l3 overrides; give
# --fit-l3 with no bands to fix all at THIRD_LIGHT: no free l3 at all, so no
# per-set l3 either). TESS by default: fixing l3
# = 0 is a strong hidden prior. On CM Dra the free fit gives l3 = -0.027
# (CROWDSAP 0.97: about the 3% SPOC subtracted), 2 ln L higher by 751, k =
# 0.9454 (Martin et al. 2024: 0.9450; 0.9642 with l3 = 0) and power-2 LD back
# at the table values (with l3 = 0 the LD ran away to I(0) ~ -0.35 to fake
# the dilution); likewise 1865220153958197504 (l3 = -0.064, CROWDSAP 0.95, 2 ln
# L +990). Where l3 is not needed it stays near 0 (two targets: -0.006).
# With the Gaia l3 prior in use, l3_TESS is the common offset from the
# per-sector l3_implied (summary.json tess_crowding.l3_map["l3_TESS"] is then
# that offset, not a third light), and --fit-l3 with no bands fixes l3 at
# l3_implied per sector (not 0).
FIT_L3_BANDS = ("TESS",)
# TESS light-ratio prior for near twins (ebfit/lightratio.py; driver --light-ratio-prior /
# --no-light-ratio-prior). Partial eclipses of similar stars leave k and J degenerate;
# L2/L1 = J k^2 predicted from the masses (Mann et al. 2019 mass-M_Ks, Mamajek colours,
# Muirhead et al. 2018 T(V, Ks)) breaks that. Optional (--light-ratio-prior); automatic (LIGHT_RATIO_PRIOR_AUTO, off) only for
# near twins, min(q, 1/q) > LIGHT_RATIO_Q_MIN, with a partial eclipse and both masses in
# the relation's range: there Dm_T is small and differential, so zero points cancel.
# The predicted-vs-fitted diagnostic is written to summary.json ('light_ratio') always.
# Width: Mann's sigma_e (in mass, per star) through the local slope, the two stars
# correlated by LIGHT_RATIO_SCATTER_RHO (0: independent, the conservative upper bound),
# plus the two conversion routes' difference and the relation's slope error, at least
# LIGHT_RATIO_SIGMA_FLOOR [mag]. K1, K2 errors propagate through the fit itself.
LIGHT_RATIO_PRIOR_AUTO = False   # tested: 10-15x weaker than the light curve on 1865; diagnostic only
LIGHT_RATIO_Q_MIN = 0.9
LIGHT_RATIO_SIGMA_E = 0.020
LIGHT_RATIO_SCATTER_RHO = 0.0
LIGHT_RATIO_SIGMA_FLOOR = 0.05
# Red-noise inflation of the TESS errors per sector (ebfit/rednoise.py; --red-noise /
# --no-red-noise): time-averaging beta from the MAP residuals, errors x beta with the
# white jitter frozen, MAP refitted; RED_NOISE_ITERATIONS rounds. Off by default.
RED_NOISE = False
RED_NOISE_ITERATIONS = 2
# Model outlying epoch RVs (free fraction f_out_rv, see ebfit/fit.py) instead
# of letting a few wild Gaia RVs inflate the RV jitter and so K1, K2 errors.
RV_OUTLIERS = True

# MCMC (ebfit/fit.py sample, ebfit/pipeline.py run). The chain runs until converged
# (length > 50 autocorrelation times for every parameter and tau stable to 1%,
# checked every ~1% of nsteps) or until nsteps, the MAXIMUM, is reached; it is then
# flagged unconverged in summary.json["mcmc"]. Burn-in (3 tau_max) and thinning
# (tau_min / 2) come from tau unless burn / thin are set. The chain is saved as it
# runs to results/<id>/chain_checkpoint.h5 and a rerun with the same setup resumes
# it. thin_by stores every 10th step only (a 70-parameter, 280-walker chain would
# otherwise be ~14 GB at 100k steps).
MCMC = dict(nsteps=100000, burn=None, thin=None, nwalkers=None, thin_by=10, converge=True,
            min_steps=5000)
