"""Step 3 (optional, strongly recommended): TESS light curves for the targets.

    python scripts/03_download_tess.py --ids 1234567890123
    python scripts/03_download_tess.py --n 20

Writes data/epochs/<source_id>_tess.csv (time_btjd, flux, flux_err, band, sector).
Light curves are normalised per sector but NOT detrended; 04_fit_system.py
detrends them once it knows where the eclipses are.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import tess_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--ids", nargs="*", type=int)
args = ap.parse_args()

targets = pd.read_csv(config.DATA / "targets.csv").set_index("source_id")
ids = args.ids or targets.index[: args.n].tolist()

for sid in ids:
    row = targets.loc[sid]
    tic, near = tess_io.find_tic(row.ra, row.dec, row.get("pmra", 0.0), row.get("pmdec", 0.0),
                                 row.phot_g_mean_mag)
    if tic is None:
        print(f"{sid}: no TIC match")
        continue
    if len(near) > 1:
        print(f"{sid}: TIC {tic}; {len(near) - 1} other TIC stars within 10\" "
              "(check contamination / set THIRD_LIGHT)")
    print(f"{sid}: G={row.phot_g_mean_mag:.2f}, TIC {tic} Tmag={float(near['Tmag'][0]):.2f}")
    files = tess_io.download_lightcurves(tic, config.DATA / "tess_raw" / str(sid))
    if not files:
        print(f"{sid}: TIC {tic} has no SPOC / TESS-SPOC light curves")
        continue
    lc = pd.concat([tess_io.read_lightcurve(f) for f in files]).sort_values("time_btjd")
    lc.to_csv(config.EPOCHS / f"{sid}_tess.csv", index=False)
    print(f"{sid}: TIC {tic}, {lc.sector.nunique()} sectors, {len(lc)} points")
