"""Extract main-sequence mass-radius isochrones from the MIST v1.2 basic
isochrone files (Choi et al. 2016; Dotter 2016; non-rotating, v/vcrit = 0)
into data/models/mist_feh<+x.xx>_<age>gyr.csv (columns mass, radius, teff).

Download (217 MB) and unpack into data/models/mist_dl/ first:
    https://mist.science/data/tarballs_v1.2/MIST_v1.2_vvcrit0.0_basic_isos.txz

    python scripts/make_mist_isochrones.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "models" / "mist_dl" / "MIST_v1.2_vvcrit0.0_basic_isos"
FEH = ("m0.50", "m0.25", "p0.00", "p0.25", "p0.50")
AGES_GYR = (1, 3, 5, 10)


def read_iso(path):
    """Blocks of one isochrone each; returns one DataFrame with all ages."""
    names, rows = None, []
    for line in open(path):
        if line.startswith("# EEP"):
            names = line[1:].split()
        elif line.strip() and not line.startswith("#"):
            rows.append(line.split())
    return pd.DataFrame(np.array(rows, float), columns=names)


def main():
    if not SRC.exists():
        sys.exit(f"{SRC} not found: download and unpack the MIST tarball first")
    for feh in FEH:
        df = read_iso(SRC / f"MIST_v1.2_feh_{feh}_afe_p0.0_vvcrit0.0_basic.iso")
        ages = np.unique(df.log10_isochrone_age_yr)
        for age in AGES_GYR:
            la = ages[np.argmin(np.abs(ages - np.log10(age * 1e9)))]
            # pre-main sequence (-1) and main sequence (0): at 1 Gyr stars below ~0.25 Msun are
            # still (slowly) contracting and MIST labels them -1
            g = df[(df.log10_isochrone_age_yr == la) & (df.phase <= 0)]
            g = g[g.star_mass <= 1.2].sort_values("star_mass")
            out = pd.DataFrame(dict(mass=g.star_mass, radius=10 ** g.log_R, teff=10 ** g.log_Teff))
            name = ROOT / "data" / "models" / f"mist_feh{feh.replace('m', '-').replace('p', '+')}_{age}gyr.csv"
            out.to_csv(name, index=False, float_format="%.5f")
            print(f"{name.name}: log age {la:.2f}, {len(out)} points, M {out.mass.min():.3f}-{out.mass.max():.3f}")


if __name__ == "__main__":
    main()
