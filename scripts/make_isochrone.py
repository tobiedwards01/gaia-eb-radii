"""Turn the Baraffe et al. (2015) BHAC15 isochrone file into mass/radius CSVs.

    curl -o data/models/BHAC15_iso.2mass \
        http://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/BHAC15_iso.2mass
    python scripts/make_isochrone.py --ages 1 5

Writes data/models/bhac15_<age>gyr.csv with columns mass, radius, teff, logg,
ready for 05_mass_radius_plot.py --isochrone.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def read_bhac15(path):
    """Return {age_gyr: DataFrame} from a BHAC15_iso.* file."""
    blocks, age, rows = {}, None, []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"!\s*t \(Gyr\)\s*=\s*([\d.]+)", line)
        if m:
            if age is not None and rows:
                blocks[age] = rows
            age, rows = float(m.group(1)), []
            continue
        parts = line.split()
        if age is not None and parts and not line.lstrip().startswith("!"):
            try:
                rows.append([float(x) for x in parts[:6]])
            except ValueError:
                pass
    if age is not None and rows:
        blocks[age] = rows
    cols = ["mass", "teff", "logL", "logg", "radius", "li"]
    return {a: pd.DataFrame(r, columns=cols) for a, r in blocks.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=config.DATA / "models" / "BHAC15_iso.2mass")
    ap.add_argument("--ages", type=float, nargs="+", default=[1.0, 5.0])
    args = ap.parse_args()

    iso = read_bhac15(args.file)
    print("ages in file (Gyr):", ", ".join(f"{a:g}" for a in sorted(iso)))
    for want in args.ages:
        age = min(iso, key=lambda a: abs(a - want))
        out = args.file.parent / f"bhac15_{age:g}gyr.csv"
        iso[age][["mass", "radius", "teff", "logg"]].to_csv(out, index=False)
        print(f"  {age:g} Gyr -> {out} ({len(iso[age])} masses, "
              f"{iso[age].mass.min():.2f}-{iso[age].mass.max():.2f} Msun)")
