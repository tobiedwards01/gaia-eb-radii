"""Realistic radius errors from the scatter between groups of TESS sectors.

    python scripts/06_sector_jackknife.py --id 1234567890123
    python scripts/06_sector_jackknife.py --id 1234567890123 --groups 5

The MCMC errors of step 4 are formal ones: with tens of thousands of TESS
points they come out far too small, since spots, detrending and limb-darkening
errors are not white noise. This script builds exactly the same fitter as
04_fit_system.py (same data, eclipse windows, priors and options: every flag
of step 4 is accepted), fits all data (MAP), then splits the TESS sectors
into contiguous groups and fits the RVs plus each group's TESS data alone
(least-squares MAP; the Gaia photometry is left out unless --with-gaia-phot).

Groups: by observing season (sectors split at gaps longer than
config.JACKKNIFE_GAP_DAYS, roughly TESS years) if that gives 3-8 groups,
else config.JACKKNIFE_GROUPS (4) contiguous groups; --groups N forces N.

For r1, r2, k, R1, R2, M1, M2 it reports the standard deviation over the
groups (the error of one group's fit) and the jackknife error of the
all-data value, sqrt(sum_g w_g (x_g - xbar)^2 / (G - 1)) with w_g the
group's share of the TESS points (sd / sqrt(G) for equal groups). Quote the
larger of that and the MCMC error. The RVs are common to all groups, so the
mass scatter only reflects the inclination; the RV part of the mass errors
comes from the MCMC.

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
    lines = ["  group  sectors" + " " * 22 + "".join(f"{k:>11s}" for k in keys)]
    for g in res["groups"]:
        secs = ",".join(map(str, g["sectors"]))
        secs = secs if len(secs) <= 28 else secs[:25] + "..."
        lines.append(f"  {g['group']:5d}  {secs:28s} " + "".join(f"{g['values'][k]:11.5f}" for k in keys))
    lines.append(f"  {'all':5s}  {'(all-data MAP)':28s} " + "".join(f"{res['full'][k]:11.5f}" for k in keys))
    for lab, s in (("sd", "sd"), ("jackknife err", "err_jackknife")):
        lines.append(f"  {lab:35s}" + "".join(f"{res['stats'][k][s]:11.5f}" for k in keys))
    lines.append(f"  {'jackknife err [%]':35s}" + "".join(
        f"{100 * res['stats'][k]['err_jackknife'] / abs(res['full'][k]):11.3f}" for k in keys))
    return "\n".join(lines)


def main():
    step4 = _step4()
    ap = step4.make_parser()
    ap.description = __doc__
    ap.add_argument("--groups", type=int, default=None,
                    help="number of contiguous sector groups (default: by observing season, else "
                         f"{config.JACKKNIFE_GROUPS})")
    ap.add_argument("--with-gaia-phot", action="store_true",
                    help="keep the Gaia photometry in every group's fit")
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
    print(f"\nJackknife over {len(groups)} groups of TESS sectors ({rule}):")
    if len(groups) < 3:
        print("  WARNING: fewer than 3 groups: the scatter is a very rough error estimate.")
    res = pipeline.jackknife_fit(fitter, theta, groups, band="TESS",
                                 keep_other_phot=args.with_gaia_phot)
    res.update(rule=rule, with_gaia_phot=bool(args.with_gaia_phot), options=ctx["extra"].get("options"))
    print("\n" + table(res))
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "jackknife.json").write_text(json.dumps(res, indent=2, default=_jsonable))
    print(f"\nWritten {out / 'jackknife.json'}")


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


if __name__ == "__main__":
    main()
