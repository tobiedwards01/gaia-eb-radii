"""Realistic radius errors from a delete-one-group jackknife over TESS sectors.

    python scripts/06_sector_jackknife.py --id 1234567890123
    python scripts/06_sector_jackknife.py --id 1234567890123 --groups 5

The MCMC errors of step 4 are formal ones: with tens of thousands of TESS
points they come out far too small, since spots, detrending and limb-darkening
errors are not white noise. This script builds exactly the same fitter as
04_fit_system.py (same data, eclipse windows, priors and options: every flag
of step 4 is accepted), fits all data (MAP), splits the TESS sectors into G
contiguous groups, and refits (least-squares MAP) all data except one group,
for each group in turn. The RVs and the Gaia photometry are in every fit
(--no-gaia-phot drops the Gaia photometry from all fits, the reference
included).

Groups: by observing season (sectors split at gaps longer than
config.JACKKNIFE_GAP_DAYS, roughly TESS years) if that gives 3-8 groups,
else config.JACKKNIFE_GROUPS (4) contiguous groups; --groups N forces N.

For r1, r2, k, R1, R2, M1, M2 (and a) it reports the delete-one-group
jackknife error of the all-data value,

    sigma_jk^2 = (G - 1) / G * sum_g (theta_(-g) - mean)^2,

and the mean of the replicates minus the all-data value (mean_minus_full: much
larger than sigma_jk means one group pulls the fit; bias_jk = (G - 1) x that is
the jackknife bias estimate). With G groups sigma_jk is
itself uncertain by ~1/sqrt(2 (G - 1)) (50% for G = 3), so a 68% interval
uses the Student-t factor t68(G - 1) (1.32 for G = 3, 1.20 for G = 4):
err68 = t68 x sigma_jk. --per-group also fits each group alone (as many
fits again) and prints that scatter as a diagnostic.

Radii: if results/<id>/chain.npz is an MCMC run of step 4 with the same run
options, the errors are combined in quadrature, sigma_R^2 = (a sigma_r)^2 +
(r sigma_a,MCMC)^2 (light curve and scale), with sigma_r = max(sigma_r,jk,
sigma_r,MCMC) and t68 applied to the jackknife part for the 68% value. If the
chain's options differ (third light, limb darkening, baselines, ...) nothing is
combined: the all-data MAP R is reported with errors a sigma_r,jk. Masses come from the MCMC alone: the RVs are shared by all groups,
so the jackknife says nothing about K1, K2.

Writes results/<id>/jackknife.json.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from ebfit import pipeline  # noqa: E402


def _step4():
    spec = importlib.util.spec_from_file_location("fit_system", ROOT / "scripts" / "04_fit_system.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def table(res):
    """Printable table of the jackknife result."""
    keys = [k for k in pipeline.JACKKNIFE_KEYS if k in res["stats"]]
    lines = ["  without  sectors" + " " * 20 + "".join(f"{k:>11s}" for k in keys)]
    for g in res["groups"]:
        secs = ",".join(map(str, g["sectors"]))
        secs = secs if len(secs) <= 26 else secs[:23] + "..."
        lines.append(f"  group {g['group']:2d} {secs:26s} " + "".join(f"{g['values'][k]:11.5f}" for k in keys))
    lines.append(f"  {'all data (MAP)':36s}" + "".join(f"{res['full'][k]:11.5f}" for k in keys))
    st = res["stats"]
    for lab, s in (("mean - all", "mean_minus_full"), ("bias_jk (G-1)(mean-all)", "bias_jk"),
                   ("jackknife err", "err_jackknife"), ("err68 (x t68)", "err68")):
        lines.append(f"  {lab:36s}" + "".join(f"{st[k][s]:11.5f}" for k in keys))
    lines.append(f"  {'jackknife err [%]':36s}" + "".join(
        f"{100 * st[k]['err_jackknife'] / abs(res['full'][k]):11.3f}" for k in keys))
    if any("sd_groups_alone" in st[k] for k in keys):
        lines.append(f"  {'sd of groups alone':36s}" + "".join(
            f"{st[k].get('sd_groups_alone', np.nan):11.5f}" for k in keys))
    return "\n".join(lines)


def main():
    step4 = _step4()
    ap = step4.make_parser()
    ap.description = __doc__
    ap.add_argument("--groups", type=int, default=None,
                    help="number of contiguous sector groups (default: by observing season, else "
                         f"{config.JACKKNIFE_GROUPS})")
    ap.add_argument("--no-gaia-phot", action="store_true",
                    help="leave the Gaia photometry out of every fit (the reference included)")
    ap.add_argument("--per-group", action="store_true",
                    help="also fit each group alone and print that scatter (twice the fits)")
    args = ap.parse_args()
    if args.no_tess:
        sys.exit("The jackknife splits the TESS data: drop --no-tess.")

    ctx = step4.prepare(args)
    fitter, theta = ctx["fitter"], ctx["theta_map"]
    tess = [s for s in fitter.phot if s.band == "TESS" and pipeline.set_sector(s.name) is not None]
    if len(tess) < 2:
        sys.exit(f"Only {len(tess)} TESS sector(s) in the fit: nothing to split.")
    times = {pipeline.set_sector(s.name): (float(s.t.min()), float(s.t.max())) for s in tess}
    groups, rule = pipeline.sector_groups(times, args.groups, gap_days=config.JACKKNIFE_GAP_DAYS,
                                          default_groups=config.JACKKNIFE_GROUPS)
    G = len(groups)
    print(f"\nDelete-one-group jackknife over {G} groups of TESS sectors ({rule}):")
    if G <= 3:
        print(f"  WARNING: only {G} groups: the jackknife error is itself uncertain by "
              f"~{100 / np.sqrt(2 * max(G - 1, 1)):.0f}% (1/sqrt(2 (G - 1))); the 68% interval "
              "uses the Student-t factor (err68). Use --groups 4-6 if the sectors allow.")
    res = pipeline.jackknife_fit(fitter, theta, groups, band="TESS",
                                 keep_other_phot=not args.no_gaia_phot, per_group=args.per_group)
    res.update(rule=rule, gaia_phot=not args.no_gaia_phot, options=ctx["extra"].get("options"))
    print("\n" + table(res))
    out = ctx["out"]
    comb = pipeline.combine_radius_errors(res["stats"], out / "chain.npz",
                                          options=ctx["extra"].get("options"))
    if comb is None:
        print("\nNo MCMC chain in results/<id>/chain.npz (run step 4 without --map-only): quote "
              "sigma_R^2 = (a sigma_r)^2 + (r sigma_a,MCMC)^2 once it exists, sigma_r = "
              "max(sigma_r,jk, sigma_r,MCMC); masses from the MCMC.")
    elif not comb["combined"]:
        res["combined"] = comb
        print(f"\nJackknife-only radii (a = {comb['a']:.4f} Rsun; chain options differ, see above):")
        for i in (1, 2):
            R = comb[f"R{i}"]
            print(f"  R{i} = {R['value']:.4f} +/- {R['sigma']:.4f} (68%: +/- {R['sigma_68']:.4f}) Rsun")
    else:
        res["combined"] = comb
        print(f"\nCombined with the MCMC ({comb['chain']}; a = {comb['a']:.4f} +/- "
              f"{comb['sigma_a_mcmc']:.4f} Rsun):")
        for i in (1, 2):
            R, M = comb[f"R{i}"], comb[f"M{i}"]
            print(f"  R{i} = {R['value']:.4f} +/- {R['sigma']:.4f} (68%: +/- {R['sigma_68']:.4f}; "
                  f"light curve part {R['from_light_curve']:.4f} (jackknife {R['from_jackknife']:.4f}, "
                  f"MCMC floor {comb['a'] * R['sigma_r_mcmc']:.4f}), scale part {R['from_a']:.4f}, "
                  f"MCMC alone {R['sigma_mcmc']:.4f}) Rsun")
            print(f"  M{i} = {M['value']:.4f} +/- {M['sigma']:.4f} Msun (MCMC)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "jackknife.json").write_text(json.dumps(res, indent=2, default=_jsonable))
    print(f"\nWritten {out / 'jackknife.json'}")


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


if __name__ == "__main__":
    main()
