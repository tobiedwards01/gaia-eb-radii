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
| `--fit-l3 <bands>` | Free third light for the listed bands, e.g. crowded TESS apertures, with a Gaussian prior (mean `THIRD_LIGHT`, sigma `THIRD_LIGHT_PRIOR_SIGMA` = 0.05) |
| `--detrend-window <days>` | Width of the TESS detrending window (default `min(1, 0.3 P)`) |
| `--no-refine-period` | Keep the Gaia period instead of refining it from the photometry |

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
| `fitted_phot_*.csv` | Fitted (detrended, trimmed) photometry with the model flux, one file per data set |

With `--map-only` the chain file holds only the best-fit vector, and there is no corner plot.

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

Two spherical, limb-darkened (quadratic) stars on a Keplerian orbit, fitted
jointly to all photometry and both stars' RVs with `emcee`. Free parameters:
P, t0, √e cos ω, √e sin ω, cos i, r1+r2, k = r2/r1, a surface-brightness ratio
per band, and K1, K2, γ, plus a normalisation and a jitter term per data set.
The occulted flux is computed by integrating the fully covered part
analytically and the partly covered ring numerically; it is accurate to ~4e-5.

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
3. **Limb darkening** values in `config.py` are placeholders. Interpolate Claret
   tables (Gaia G and TESS bands) at each star's Teff/log g once you have them.
4. **Third light.** TESS pixels are 21″; check neighbours (03 warns you) and fit
   or fix `THIRD_LIGHT`. A fitted l3 has a Gaussian prior of width
   `THIRD_LIGHT_PRIOR_SIGMA` (0.05: PDCSAP is already crowding-corrected);
   widen it only for a known, uncorrected contaminant.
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
