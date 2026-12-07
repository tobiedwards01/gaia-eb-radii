"""Step 2: download Gaia epoch photometry and (DR4) epoch RVs for the targets.

    python scripts/02_download_gaia_epochs.py              # first 20 targets
    python scripts/02_download_gaia_epochs.py --n 200
    python scripts/02_download_gaia_epochs.py --ids 1234567890123 ...

Raw archive tables go to data/raw/, cleaned CSVs to data/epochs/:
    <source_id>_gaia_phot.csv   time_btjd, flux, flux_err, band
    <source_id>_gaia_rv.csv     time_btjd, rv1, rv1_err, rv2, rv2_err
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import gaia_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--ids", nargs="*", type=int)
args = ap.parse_args()

ids = args.ids or pd.read_csv(config.DATA / "targets.csv").source_id.head(args.n).tolist()
raw = config.DATA / "raw"
config.EPOCHS.mkdir(parents=True, exist_ok=True)

products = [(config.RETRIEVAL_PHOT, "phot")]
if config.RETRIEVAL_RV:
    products.append((config.RETRIEVAL_RV, "rv"))

for retrieval, kind in products:
    print(f"Downloading {retrieval} for {len(ids)} sources ...")
    paths = gaia_io.download_epoch_products(ids, config.DATALINK_RELEASE, retrieval, raw)
    print(f"  {len(paths)} files")
    for path in paths:
        sid = path.stem.split("_")[-1]
        tab = Table.read(path)
        try:
            if kind == "phot":
                df = gaia_io.normalise_photometry(tab, config.GAIA_TIME_ZERO_JD, config.PHOT_COLUMNS)
            else:
                df = gaia_io.normalise_rv_double(tab, config.GAIA_TIME_ZERO_JD, config.RV_COLUMNS)
        except KeyError as err:
            print(f"  {sid}: {err}")
            continue
        df.to_csv(config.EPOCHS / f"{sid}_gaia_{kind}.csv", index=False)
        print(f"  {sid}: {len(df)} {kind} epochs")

missing_rv = [i for i in ids if not (config.EPOCHS / f"{i}_gaia_rv.csv").exists()]
if config.RETRIEVAL_RV and missing_rv:
    print(f"\n{len(missing_rv)} sources have no epoch RVs; the fit will fall back on "
          "priors from the Gaia orbit solution for those.")
