# Masses and radii of eclipsing binaries from Gaia DR4

A student research project built on **Gaia Data Release 4** (released 2 Dec 2026).

## The idea in one paragraph

An eclipsing binary that also shows both stars' spectral lines (a double-lined,
"SB2" system) gives you a star's mass and radius directly from geometry and
Kepler's laws, with no stellar models needed. The radial velocities give
M sin³i, the eclipses give the inclination i and the radii as fractions of the
orbit. Gaia DR4 is the first Gaia release with **per-epoch radial velocities for
double-lined stars** (`EPOCH_PARAMETERS_RVS_DOUBLE`) alongside 66 months of epoch
photometry, for an all-sky sample. Combined with TESS light curves, that can
add many new systems with directly measured masses and radii. The science target
is **low-mass (K/M dwarf) stars**, where models are known to predict radii a few
percent smaller than observed ("radius inflation"). Whether that offset depends
on metallicity, orbital period (tidal spin-up and magnetic activity) or mass is
still debated, and the main limit is the small number of well-measured systems.

## Status: what is tested and what is not

| Part | Status |
|---|---|
| Light-curve and RV model (`ebfit/model.py`) | Tested against exact geometry and a brute-force pixel integration (`tests/`) |
| Mass/radius formulae (`ebfit/physics.py`) | Round-trip tested |
| Full fit (`ebfit/fit.py`, `pipeline.py`) | Inject-and-recover test on simulated Gaia DR4 + TESS data (`scripts/demo_synthetic.py`); see "Demo result" below |
| Gaia archive queries / downloads | **Not yet run against the real archive** (it was unreachable from where this was written). Table and column names for DR4 are assumptions, marked `VERIFY` in `config.py` |
| TESS download | Written against the MAST API, not yet run |

So the first real job is Step 0 below: check the DR4 schema and fix any names.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest            # should report all tests passing
python scripts/demo_synthetic.py --nsteps 3000 --burn 1000   # ~10-20 min on a laptop
```

## Demo result (simulated data)

`scripts/demo_synthetic.py` simulates a K/M-dwarf pair (0.60 + 0.45 Msun,
0.600 + 0.450 Rsun, P = 3.215 d) as Gaia DR4 would see it (140 G-band epochs,
35 SB2 RV epochs at 3 km/s) plus one TESS sector, and fits it from scratch
given only the period:

| | truth | fitted | precision | offset |
|---|---|---|---|---|
| M1 [Msun] | 0.600 | 0.588 ± 0.014 | 2.3% | −0.9σ |
| M2 [Msun] | 0.450 | 0.447 ± 0.012 | 2.6% | −0.2σ |
| R1 [Rsun] | 0.600 | 0.598 ± 0.005 | 0.8% | −0.4σ |
| R2 [Rsun] | 0.450 | 0.446 ± 0.004 | 0.8% | −1.0σ |
| i [deg] | 88.20 | 88.217 ± 0.014 | | +1.2σ |
| e | 0.020 | 0.0193 ± 0.0004 | | −1.9σ |

The mass precision is set by the Gaia RV errors (more epochs or better RVs
help); the radius precision comes from TESS. That demo run used 4000 steps,
which is only ~22 autocorrelation times: use the longer default for real fits.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 0 | `00_explore_schema.py` | `docs/schema_gaiadr4.txt`: every DR4 table, and columns of the relevant ones |
| 1 | `01_select_targets.py` | `data/targets.csv`: SB2 eclipsing binaries passing the cuts in `config.SAMPLE` |
| 2 | `02_download_gaia_epochs.py` | `data/epochs/<id>_gaia_phot.csv`, `<id>_gaia_rv.csv` |
| 3 | `03_download_tess.py` | `data/epochs/<id>_tess.csv` |
| 4 | `04_fit_system.py --id <id>` | `results/<id>/`: see "Fitting a system" below |
| 5 | `05_mass_radius_plot.py --isochrone iso.csv` | mass-radius diagram and radius offsets from the model |
| 6 | `06_sector_jackknife.py --id <id>` | `results/<id>/jackknife.json`: realistic radius errors from the scatter between groups of TESS sectors (see below) |

Tip: set `RELEASE = "gaiadr3"` in `config.py` to test steps 0-4 on DR3 first.
DR3 has epoch photometry but no epoch RVs, so masses then come from priors on
Gaia's SB2 orbit solution.

## Fitting a system (step 4)

```bash
python scripts/04_fit_system.py --id <id> --map-only       # best fit only: minutes
python scripts/04_fit_system.py --id <id>                  # full emcee MCMC: hours
```

Flags beyond the basics (`--no-tess`, `--bands`, `--nsteps`, `--burn`):

| Flag | Effect |
|---|---|
| `--map-only` | Stop after the best fit, with no uncertainties. Use it to check the plots before the long MCMC |
| `--fit-ld <bands>` | Free limb darkening for the listed bands (e.g. `TESS`), as Kipping (2013) q1/q2 with one law for both stars |
| `--fit-l3 <bands>` | Free third light for the listed bands with a Gaussian prior (mean `THIRD_LIGHT`, sigma `THIRD_LIGHT_PRIOR_SIGMA` = 0.05), either sign. Default `TESS` (`config.FIT_L3_BANDS`, see "Third light and crowding" below); `--fit-l3` with no bands fixes all: no free l3 and no per-set l3 (l3 = `THIRD_LIGHT`, or with the Gaia l3 prior each sector's l3_implied) |
| `--ld-i0-min [x]` | Limit the fitted power-2 limb intensity I(0) = h1 − h2 to ≥ x (default x: `LD_I0_MIN` = −0.05). Off by default (`LD_I0_CONSTRAIN`): see "Limb-darkening sanity" below |
| `--window-inflate <x>` | Eclipse-window half-width in units of (r1 + r2) of projected separation (default `WINDOW_INFLATE` = 2). Widen it for long-cadence FFI data |
| `--min-side <n>` | Fixed minimum number of out-of-eclipse points on each side of a kept eclipse (default: adaptive, see below) |
| `--detrend-window <days>` | Width of the TESS detrending window (default `min(1, 0.3 P)`) |
| `--no-refine-period` | Keep the Gaia period instead of refining it from the photometry |
| `--ld-law power2\|quad` | Limb-darkening law (default `config.LD_LAW = "power2"`). Power-2 coefficients come from Claret & Southworth (2022, A&A 664, A128; 2023, A&A 674, A63) at each star's Teff and log g; `quad` uses the `config.LIMB_DARKENING` placeholders |
| `--ld-prior <bands>` | Bands whose power-2 LD is fitted per star (Maxted's h1, h2, in the box 0 < h1 < 1, 0 < h2 < 1.5) with Gaussian priors (`LD_PRIOR_SIGMA`) on the tabulated values (default `TESS`); other bands keep the tabulated values fixed. `--ld-prior` with no bands fixes all |
| `--teff <K>` | System Teff for the LD tables (default: from Gaia BP-RP via the Mamajek dwarf sequence; the secondary's Teff follows from the fitted surface-brightness ratio) |
| `--baseline-deg <n>` | Degree of the local baseline fitted to the raw TESS flux around each eclipse (default 2; see below). `0`: fit the detrended flux instead, as before |
| `--no-j-per-set` | One surface-brightness ratio for all TESS sectors instead of one per sector |
| `--l3-per-set <bands>` | Third light per data set (TESS: per sector) with a Gaussian prior of width `L3_SET_PRIOR_SIGMA` (0.02) around the band value. Default: TESS for crowded targets (CROWDSAP < 0.9) or when the Gaia l3 prior is in use, else none; only for bands in `--fit-l3` |
| `--gaia-l3-prior` / `--no-gaia-l3-prior` | Use (or never use) the Gaia DR3 third light as the TESS l3 prior. Default: off (`config.L3_PRIOR_FROM_GAIA = False`), on for crowded targets (median CROWDSAP < 0.9). Computed as a diagnostic either way; see "Gaia-based third light" below |
| `--require-gaia-l3` | Exit with code 2 if the Gaia l3 cannot be computed for every TESS sector, instead of falling back (batch runs) |
| `--map-workers <n>` / `--map-workers-max <n>` / `--mcmc-procs <n>` | Jacobian worker processes (fixed, or a cap on the automatic choice) and the MCMC pool cap; see "Running at scale" |
| `--light-ratio-prior` / `--no-light-ratio-prior` | Use (or never use) a Gaussian prior on the TESS light ratio J k² predicted from the masses. Default: off; with `LIGHT_RATIO_PRIOR_AUTO = True`, on for near twins (min(q, 1/q) > `LIGHT_RATIO_Q_MIN` = 0.9) with partial eclipses and masses inside the relation's range; the predicted-vs-fitted diagnostic is always in `summary.json` (`light_ratio`). See "Near twins and red noise" below |
| `--red-noise` / `--no-red-noise` | Inflate each TESS sector's errors by its red-noise factor β and refit (default off, `config.RED_NOISE`); β per sector in `summary.json` (`red_noise`) |

TESS is split into one data set per sector (`tess_s<N>`), each with its own
jitter, and by default its own surface-brightness ratio `J_tess_s<N>` (spots
change it from sector to sector). Only the eclipses are fitted: around each
eclipse (a window of 2 x (r1 + r2) in projected separation) the model is
fitted to the raw PDCSAP flux multiplied by a polynomial in time whose
coefficients are solved by weighted linear least squares at every likelihood
evaluation (variable projection), so the eclipse baselines don't depend on
any detrending. Points outside the windows are not used at all: the model has
no ellipsoidal, reflection or beaming terms, so they carry no information on
the radii, and sharing a jitter with the raw in-eclipse points they would
misweight the eclipses. Eclipses cut by data gaps are dropped and listed:
each side needs at least `ECLIPSE_MIN_SIDE_FRACTION` (0.5) of the
out-of-eclipse points of a complete wing in that sector (about 10 for 2-min
data; 1 for 30-min FFIs, which a fixed count would have dropped entirely).
A complete wing is the larger of the most points any event of that type has
on one side and the number expected from the geometry,
(inflate − 1.05)(r1 + r2) P √(1 − e²) / (2π(1 ± e sin ω)) / cadence, so a
sector whose events are all truncated is not mistaken for complete (
`--min-side` fixes a number instead). With fewer than 3 points in a complete
wing the fit warns that the baselines are poorly constrained. If a sector's windows hold
only primaries or only secondaries, the fit warns: its `J_tess_s<N>` then
rests on one eclipse depth, and with `--l3-per-set` J and l3 of that sector
are separated only by the l3 prior. `summary.json` lists the primary and
secondary windows per sector under `eclipse_windows`.

The baselines are profiled out in the best fit and marginalised (exact
Gaussian integral over the coefficients, flat priors) in the MCMC
(`config.MARGINALISE_BASELINES_MCMC`). The best fit uses a trust-region
least-squares optimiser (`EBFitter.optimise`, `method="lsq"`; Powell is still
available) and caches the eclipse geometry, so per-sector parameters cost
little: the CM Dra best fit (25 sectors, 75k points, 69 parameters) takes
~2-3 min instead of hours. Plots combine all sectors of a band;
`summary.json` lists per-set J, l3, rms, jitter and exposure time under
`photometry`.

**Exposure time.** TESS 2-min data are smeared over the 2-min exposure;
ignoring that makes r1, r2 ~0.05% too large. The model is averaged over each
exposure: the cadence from the light-curve header (`TIMEDEL`, else
`FRAMETIM` x `NUM_FRM`; `tess_io.read_lightcurve` stores it, and for older
CSVs step 4 reads it from `data/tess_raw/<id>/`), else the median time step
of each sector, and the
model uses `EXPOSURE_SUBSAMPLES_PER_120S` = 5 sub-samples per 120 s (9 for
200 s, 75 for 30-min FFIs) and none for 20-s data or Gaia
(`EXPOSURE_UNSMEARED_MAX_S`). Only exposures that can overlap an eclipse are
supersampled, on a fine grid in orbital phase, so it costs little time.

**Third light and crowding.** SPOC's PDCSAP flux has (1 − `CROWDSAP`) of
the aperture flux subtracted as contamination; an error in that estimate is
a third light of either sign (negative: over-subtracted), which must not be
restricted to l3 ≥ 0. Step 4 prints `CROWDSAP` per sector (from the
light-curve headers), warns below `CROWDSAP_WARN` = 0.9 and then also fits
l3 per sector (`L3_PER_SET_IF_CROWDED`; the correction differs between
sectors; `--l3-per-set` with no bands switches it off), and stores
in `summary.json` (`tess_crowding`) the CROWDSAP per sector, the l3 that
would appear if the subtracted contamination were not there at all
(CROWDSAP − 1), the fitted l3 and the contaminating fraction of the
aperture flux it implies, 1 − CROWDSAP/(1 + l3) (SPOC assumed
1 − CROWDSAP). TESS l3 is free by default: on
CM Dra, l3 fixed at 0 gave k = 0.964 (Martin et al. 2024: 0.945) with the
limb darkening running away to I(0) ≈ −0.35 to fake the missing dilution;
free, l3 = −0.027 (CROWDSAP 0.97, i.e. about what SPOC subtracted),
k = 0.9454, the LD back at the tables, and 2 ln L higher by 751.

Per-sector l3 is bounded below by max(CROWDSAP − 1 − 0.05, −0.6) (−0.1
where CROWDSAP is unknown) rather than a global −0.1, and its prior width
is max(`L3_SET_PRIOR_SIGMA`, 0.1 (1 − CROWDSAP)): on 2054464556287815168
sector 81 sat on the old bound at −0.099 with CROWDSAP 0.535. After the MAP,
a warning (and `l3_physical_check` in `summary.json`, per set) flags any l3
below CROWDSAP − 1, i.e. a negative implied contamination. If that and the
limb-darkening warning below occur together, an escalated WARNING says that
l3 and limb darkening are trading off and the radii are not reliable without
an external light ratio (`l3_ld_degeneracy_warning`).

**Gaia-based third light** (`ebfit/contamination.py`). For each TESS
light-curve file the Gaia DR3 sources within 2.5′ (one TAP cone query,
brightest first, with a `COUNT(*)` to catch a row-limit overflow, retried once
and cached atomically in `data/gaia_neighbours_<id>_r2.5_cache.csv`) are moved
with their proper motions to the sector's mid-time, placed with the APERTURE
extension's WCS, given TESS magnitudes with the TIC-8 relation (Stassun et al.
2019, eq. 1-2; the target uses the header `TESSMAG`, the value SPOC's CROWDSAP
was computed with), spread with a Gaussian PSF whose width reproduces SPOC's
FLFRCSAP for the target (0.8-1.1 px for our targets), and summed over the
optimal-aperture pixels. That gives the true contamination C_true and
l3_implied = CROWDSAP / (1 − C_true) − 1 (inverse of the formula above). Each
file is processed on its own: one with a missing CROWDSAP or an unreadable
header is reported and left out without affecting the other sectors.

*As a diagnostic* it is always computed when the light-curve files are there
(`L3_GAIA_DIAGNOSTIC`): `summary.json` `tess_l3_gaia` holds the per-sector
C_true, l3_implied and errors, the fitted l3 of each sector (`l3_map`), its
pull (l3_map − l3_implied) / σ, and a `tension` summary (the common offset
fit − Gaia with its significance, the chi² of the sector scatter about it,
the largest pull), and step 4 prints the same as one line. `prior_used` and
`prior_reason` record whether it also served as the prior.

*As the prior* it is off by default (`L3_PRIOR_FROM_GAIA = False`;
`--gaia-l3-prior` to switch it on), except for crowded targets (median
CROWDSAP < `CROWDSAP_WARN`, `L3_GAIA_PRIOR_IF_CROWDED`), where it carries
real information. With the prior and `--fit-l3 TESS`, `l3_TESS` is **one
common offset d** (prior 0 ± σ_common: the error shared by all sectors, T
magnitudes and PSF shape, at least `L3_GAIA_SIGMA_FLOOR` = 0.005). Each sector
responds to it with its own sensitivity w_s: the Monte Carlo's draws with
only the shared perturbations define a single common factor, and w_s is the
sector's loading on it relative to the median (a sector where the neighbours
contribute more moves more). Sector s then has l3 = l3_implied + w_s d, or,
with per-sector l3 (the default then, `L3_PER_SET_WITH_GAIA_PRIOR`), a
parameter `l3_tess_s<N>` with prior l3_implied + w_s d ± σ_indep (pointing,
field-dependent PSF; at least `L3_GAIA_SET_SIGMA_FLOOR` = 0.01). σ_common is
never folded into the per-sector widths, so 25 sectors cannot average it
down. With the prior and `--fit-l3` without TESS, l3 is fixed at each
sector's l3_implied. **Then `tess_crowding.l3_map["l3_TESS"]` in
`summary.json` is that offset, not a third light** (`l3_TESS_is_offset`,
`l3_map_note`); `tess_crowding.per_sector[*].l3_map` is always the l3 the
sector's model used. Offline, or without light-curve files, the
CROWDSAP-based prior above is used, unless `--require-gaia-l3`. CM Dra:
C_true 1.7-2.6% (the white dwarf companion ~1.5-2%, a background star 0.4%)
against SPOC's 2.5-3.2%, so l3_implied = −0.001 to −0.011.

**Near twins and red noise** (`ebfit/lightratio.py`, `ebfit/rednoise.py`).
Partial eclipses of two similar stars fix r1 + r2 and roughly J, but not k:
k and J trade off along the light ratio L2/L1 = J k². The *light-ratio prior*
predicts the TESS magnitude difference from the masses of the current K1, K2,
P, e and i: Mann et al. (2019) mass–M_Ks (n = 5, their Table 6), the Mamajek
dwarf sequence for V − Ks, and Muirhead et al. (2018) T(V, Ks); for near
twins only the slope dM_T/dM matters. Its width (fixed at the MAP masses) adds
Mann's 2% intrinsic scatter for each star independently (an upper bound), the
difference from a second conversion route (TIC-8 T(G, BP − RP)), the
relation's slope error and a 0.05 mag floor; the K1, K2 errors propagate
through the fit. A mass–luminosity relation is used, not a mass–radius one:
activity changes radius and Teff at nearly fixed luminosity, and a mass–radius
prior would be circular here. Prior and diagnostic use the mean of
−2.5 log₁₀(J_sector k²) over the TESS sectors. *Red noise:* for each TESS
sector the MAP residuals in the eclipse windows are binned at 0.5–2× the
ingress duration and compared with the white-noise expectation computed
exactly through the per-window baseline fit (Pont et al. 2006; Winn et al.
2008); β = max(1, median ratio). The sector's total per-point sigma (error and
fitted jitter) is multiplied by β, its jitter frozen (so it cannot shrink to
undo β), and the MAP refitted; β is recomputed once and the MAP refitted again
(`RED_NOISE_ITERATIONS` = 2). 06 and 08 rebuild the fit with the same options.

**Systematics block.** After the main MAP, step 4 refits (MAP, from the main
solution) (i) with the TESS l3 fixed at 0 and (ii) with the limb darkening
fixed at the table values and l3 free, prints r1, r2, k, R1, R2, M1, M2 of
each beside the main fit, and stores them in `summary.json` under
`systematics` with the largest |ΔR|/R relative to the main fit. Quote that
as the model-systematic term alongside the jackknife error (`--no-systematics`
skips it; a variant with nothing free to fix is skipped).

**Limb-darkening sanity.** `summary.json` (`limb_darkening_fit`) gives each
star's fitted h1, h2, their offsets from the table values in prior widths
(`h1_sigma`, `h2_sigma`), I(0) = h1 − h2 and the table's I(0); a WARNING is
printed (and listed under `warnings`) when an h is more than 3 widths off or
I(0) < −0.05. A runaway like that means the LD is absorbing something else
(third light, baselines): investigate rather than clamp. `--ld-i0-min`
imposes I(0) ≥ −0.05 (a steep one-sided penalty); on CM Dra it moved k only
from 0.964 to 0.963 and fitted worse, so it is off by default.

**Limb-darkening centres.** The power-2 coefficients are looked up first at
the log g and J of the starting guess, then again at the MAP solution; if any
moved by more than `LD_REFRESH_SIGMA` (0.25) prior widths, the priors (and
fixed values) are updated and the MAP fit is repeated once. The changes are
printed and stored in `summary.json` (`limb_darkening`). A Teff or log g
outside the tables (or in a hole at the end of a grid row) is clamped to the
nearest valid grid point with a WARNING instead of stopping the run
(`ld_table_clamped` in `summary.json`). The fitted and tabulated h1, h2, c
and alpha of each star are under `limb_darkening_fit`.

**Realistic errors (step 6).** With ~80k TESS points the MCMC errors on the
radii are formal ones and far too small: spots, residual systematics and
limb darkening are not white noise. Run

```bash
python scripts/06_sector_jackknife.py --id <id>             # groups by observing season
python scripts/06_sector_jackknife.py --id <id> --groups 5  # 5 contiguous groups of sectors
```

It builds the same fitter as step 4 (it accepts all of step 4's flags), fits
all data, splits the TESS sectors into G groups and refits all data except
one group, for each group in turn (delete-one-group jackknife; least-squares
MAP; the RVs and the Gaia photometry are in every fit, `--no-gaia-phot`
drops the latter everywhere). By default the sectors are grouped by
observing season (split at gaps longer than `JACKKNIFE_GAP_DAYS` = 75 d,
roughly TESS years) if that gives 3-8 groups, else into `JACKKNIFE_GROUPS` =
4 contiguous groups. For r1, r2, k, R1, R2, M1, M2 and a it reports

* the jackknife error of the all-data value,
  σ_jk² = (G − 1)/G Σ_g (θ₋g − θ̄)², θ₋g the fit without group g;
* `mean_minus_full`, the mean of the replicates minus the all-data value (a
  shift of several σ_jk means one group pulls the fit), and the jackknife
  bias estimate `bias_jk` = (G − 1) × that;
* err68 = t68 · σ_jk, the half-width of a 68% interval with the Student-t
  factor for G − 1 degrees of freedom (1.32 for G = 3, 1.20 for G = 4).
  With G groups σ_jk is itself uncertain by ~1/√(2(G − 1)) (50% for G = 3),
  and the script warns for G ≤ 3.

`--per-group` also fits each group alone and prints that scatter (as many
fits again). Radii: if `results/<id>/chain.npz` holds a step-4 MCMC, the
script combines the light-curve and scale errors in quadrature,
σ_R² = (a · σ_r)² + (r · σ_a,MCMC)², with σ_r = max(σ_r,jk, σ_r,MCMC) (t68 on
the jackknife part for the 68% value); quote that rather than the larger of
the two. If the chain's run options (third light, limb darkening, baselines,
...) differ from the jackknife run's, nothing is combined: the script says so
and reports the all-data MAP R with errors a · σ_r,jk. Masses come
from the MCMC alone: the RVs are shared by all groups, so the jackknife says
nothing about K1 and K2. Output: `results/<id>/jackknife.json`.

Recommended workflow: run with `--map-only` first, inspect
`light_curves.png`, `eclipse_zoom.png` and `rv_curve.png`, and only then run
the full MCMC. The MCMC spreads walkers over all but one CPU core (fork on
Linux/macOS, spawn on Windows), up to half the number of walkers.

Each system writes to `results/<source_id>/`:

| File | Contents |
|---|---|
| `summary.json` | Best-fit and derived parameters (M, R, logg, i, e, a) with uncertainties |
| `chain.npz` | Flattened MCMC chain and parameter names |
| `light_curves.png` | Phase-folded photometry and model, per data set |
| `eclipse_zoom.png` | Binned residuals around each eclipse |
| `rv_curve.png` | RV curves; Gaia RV label swaps are marked with black x |
| `corner_absolute.png` | Corner plot of the absolute parameters (full MCMC only) |
| `fitted_phot_*.csv` | Fitted photometry (TESS: the raw flux in the eclipse windows; trimmed and detrended with `--baseline-deg 0`) with the model, its baseline and the set name, one file per band |
| `jackknife.json` | From step 6: delete-one-group radii and masses, jackknife errors, mean_minus_full, bias_jk, t68, and the radius errors combined with the MCMC |

With `--map-only` the chain file holds only the best-fit vector, and there is no corner plot.

## Running at scale

Every fit used to run on one core. Two things now use the rest of the machine,
and by default at most 85% of it (`fit.cpu_budget()` = floor(0.85 × logical
cores), 30 of 36), so the PC stays usable.

**Parallel MAP.** The best fit is dominated by the finite-difference Jacobian (two full model evaluations per
geometry parameter, serially). `04_fit_system.py --map-workers N` spreads those evaluations over N processes
(spawn pool on Windows, the fitter is pickled once to a temp file). The result is bit-identical to the serial fit
(tested). The default is automatic: serial for small fits, `min(16, cpu_budget())` (or `--map-workers-max`)
once (data points x free parameters) exceeds `fit.MAP_PARALLEL_MIN_WORK` (about 15 TESS sectors);
`--map-workers 1` forces serial. `--mcmc-procs N` caps the MCMC pool (default `cpu_budget()`). Workers
ignore Ctrl-C (the parent terminates the pool), a dead worker raises an error instead of hanging, and
leftover `ebfit_*.pkl` temp files older than a day are swept. On Windows the workers run under the base
interpreter's `pythonw.exe` (no console windows); exceptions in a worker, also during its start-up, are
re-raised in the parent with the worker's traceback (`fit.WORKERS_PYTHONW = False` to switch off).

**Batch runner.** `scripts/07_batch.py` runs steps 4 (and, with `--jackknife`, 6) for many targets at once:

    python scripts/07_batch.py --all --jackknife --jk-args "--groups 5"
    python scripts/07_batch.py --id-file ids.txt --jobs 4 --fit-args "--map-only --require-gaia-l3"

Targets come from `--ids`, `--id-file` (one per line) or `--all` (`data/targets.csv`). Each runs as its own
subprocess (no console window, its own process group) with its log appended to `results/logs/<id>_<step>.log`
under a timestamped header. `--fit-args "..."` (and anything after a bare `--`) go to 04 and to 06, which
rebuilds the same fit; `--jk-args "..."` go to 06 only (`--groups` in the fit arguments is an error).
After a step exits 0 a stamp `results/<id>/.done_<step>.json` records the step, its arguments and the code
version (git HEAD, dirty flag, newest mtime of `ebfit/`, `scripts/`, `config.py`); a step is skipped only when
its output exists and the stamp matches the arguments and is newer than the code (a jackknife also newer than
the fit), unless `--force`, so an interrupted batch resumes by rerunning the same command. `--timeout S` kills
a step after S seconds (status `timeout`). `results/batch_status.csv` gets one row per target and run (ok,
skipped, failed, timeout, cancelled); a lock file `results/.batch.lock` keeps two runners apart. Failures do
not stop the batch; Ctrl-C stops new work at once, kills the children with their worker processes
(`taskkill /T /F`) and marks them `cancelled`. On Windows the system does not sleep while a batch runs (the
display may; `--allow-sleep` to opt out). `--dry-run` prints the plan.
On a terminal it shows a live bar (done / running / failed, ETA from the recent per-target times) and one line
per running target (MAP round, systematics, MCMC step, jackknife group); `--no-progress` gives plain log lines.
Children print `[progress]` lines (MAP rounds, every 2% of the MCMC when not on a terminal), so logs stay small.

**Choosing jobs and workers.** The budget is `jobs x workers x threads <= cores` (`--cores`, default
floor(0.85 × logical cores); `--threads` BLAS threads per process, default 1, enforced through
`OMP/MKL/OPENBLAS_NUM_THREADS`). `--jobs` defaults to as many targets as fit the cores, lowered until
jobs × (0.5 GB + 0.3 GB × MAP workers) fits in 85% of the RAM; each job then gets `cores // jobs` as the
cap on its automatic Jacobian workers (`--map-workers-max`; small fits stay serial) and on its MCMC
processes. Rules of thumb: many targets (more than cores / 4): let jobs fill the machine, one worker each,
since that has no pool overhead. Few big targets (e.g. 25 sectors): `--jobs 1 .. 3` so that each gets 8-16
workers. The MAP stops scaling at about 8-16 processes (the serial parts, such as the jitter updates and the
trust-region steps, remain), and hyperthreads count as cores in `--cores`, so physical cores are the better
budget for pure number crunching.

**Measured** (CM Dra, 25 TESS sectors, 63k points, 70 parameters; 18 cores / 36 threads): one geometry-changing
residual evaluation 18 ms on an idle machine (80 ms with five other fits running), a per-set-only one 3-8 ms;
the serial Jacobian is about 2.3 s, so about 90% of the least-squares time. A two-round MAP from a perturbed
start: 64 s serial, 31 s with 4 workers, 22 s with 8, 20 s with 16 (3.2x, results identical). Pool start-up is
about 1-2 s per `optimise` call, which is why small fits stay serial.

## Isochrone comparison (step 5)

Download the BHAC15 isochrones, convert them to mass-radius CSVs, and plot
the Gaia/TESS masses and radii against them:

```bash
curl -o data/models/BHAC15_iso.2mass http://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/BHAC15_iso.2mass
python scripts/make_isochrone.py --ages 1 5          # writes data/models/bhac15_1gyr.csv, bhac15_5gyr.csv
python scripts/05_mass_radius_plot.py --isochrone data/models/bhac15_5gyr.csv data/models/bhac15_1gyr.csv
```

The lower panel shows residuals relative to the first file; the other files
show the age spread. Output: `results/mass_radius.png` and `results/mass_radius.csv`.

## Quick look

`python scripts/quicklook.py` phase-folds the Gaia G photometry, the TESS
light curves and the Gaia RVs of every downloaded target on the Gaia period,
as a sanity check before any MCMC. Output: `results/quicklook.png`.

## The model

Two spherical, limb-darkened (power-2 or quadratic) stars on a Keplerian orbit, fitted
jointly to all photometry and both stars' RVs with `emcee`. Free parameters:
P, t0, √e cos ω, √e sin ω, cos i, r1+r2, k = r2/r1, a surface-brightness ratio
per band, and K1, K2, γ, plus a normalisation and a jitter term per data set.
The occulted flux is computed by integrating the fully covered part
analytically and the partly covered ring numerically (20 tanh-sinh nodes);
it is accurate to ~2e-9 for both laws.

**Limits (deliberate, to keep it understandable):** no tidal distortion,
reflection, beaming, spots or light-travel time. Restrict to well-detached
systems (r1 + r2 ≲ 0.3, which in practice means P ≳ 1.5 d for M dwarfs) or move
to a full code (`ellc`, `PHOEBE 2`, `JKTEBOP`) for the final numbers. A
cross-check of a few systems against JKTEBOP would make a good thesis section.

## Things that will bite

1. **Gaia photometry alone cannot give precise radii.** ~140 epochs over 66
   months put only ~10 points inside eclipses. That pins down the inclination
   (good enough for masses) but not the radii. TESS is what makes radii precise.
2. **Radius ratio vs light ratio degeneracy** for partial eclipses: k and J trade
   off. A spectroscopic light ratio (from the RVS line depths) as a prior is the
   standard fix and would be a good addition.
3. **Limb darkening.** For near-total eclipses of similar stars, LD, k and l3
   are degenerate: free LD goes unphysical. The power-2 tables
   (`ebfit/ld.py`) give priors; check the fitted h1, h2 against them.
4. **Third light.** TESS pixels are 21″; check neighbours (03 warns you).
   TESS l3 is fitted by default with a Gaussian prior of width
   `THIRD_LIGHT_PRIOR_SIGMA` (0.05) around 0, either sign: PDCSAP is
   crowding-corrected, but the correction can be off by about 1 − CROWDSAP.
   Widen it only for a known, uncorrected contaminant.
5. **Time systems.** Gaia epochs are BJD(TCB) − 2455197.5 (VERIFY for DR4), TESS
   is BJD(TDB) − 2457000. Everything is converted to BTJD; the TCB/TDB
   difference (~tens of seconds) is negligible here.
6. **ω convention.** The model uses ω of the primary's orbit. Check that Gaia's
   `arg_periastron` uses the same convention before using it for anything more
   than a starting guess.
7. **Spots.** M dwarfs are active. The TESS detrending divides out slow
   variability, but spot crossings during eclipse will add scatter. Inspect the
   residuals.
8. **Convergence.** The fit prints chain length / autocorrelation time; aim for
   more than 50.
9. **Formal errors.** The MCMC radius errors from tens of thousands of TESS
   points are far too small. Use the sector jackknife (step 6).

## Suggested plan

1. **Week 1:** run the tests and demo; read the DR4 documentation on epoch RVs
   and non-single-star solutions; run Step 0 and fix `config.py`.
2. **Weeks 2–3:** Steps 1–3; look at the target list; pick 3–5 bright, clearly
   detached systems with TESS 2-min data.
3. **Weeks 3–6:** fit them; validate one against a literature system (pick a
   well-studied EB from DEBCat that Gaia also observed) to show the pipeline
   reproduces published masses and radii.
4. **Weeks 6–10:** scale up; compare with MIST/BaSTI isochrones; test whether
   the radius offset correlates with period, metallicity or activity.

## Background reading

- Torres, Andersen & Giménez (2010, A&ARv 18, 67): accurate masses and radii of normal stars, and the standards for this field.
- Southworth's DEBCat catalogue of well-studied detached eclipsing binaries (find it online; useful for validation targets).
- Prša et al. (2016, AJ 152, 41): IAU nominal solar values (used here).
- Choi et al. (2016, ApJ 823, 102): MIST stellar models.
- Claret's limb-darkening tables for the Gaia and TESS passbands.
- Papers on M-dwarf radius inflation, e.g. by Feiden & Chaboyer, and the Mann et al. empirical M-dwarf relations.
- The Gaia DR4 documentation and performance-verification papers (non-single stars, RVS epoch data).
