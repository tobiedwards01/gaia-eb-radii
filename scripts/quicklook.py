"""Phase-fold Gaia photometry, TESS and Gaia RVs on the Gaia period for each
downloaded target: a sanity check before spending time on MCMC fits.

    python scripts/quicklook.py     -> results/quicklook.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

tg = pd.read_csv(config.DATA / "targets.csv")
tg = tg[[(config.EPOCHS / f"{s}_gaia_phot.csv").exists() for s in tg.source_id]]
fig, axes = plt.subplots(len(tg), 3, figsize=(14, 2.6 * len(tg)), squeeze=False)
for ax, (_, r) in zip(axes, tg.iterrows()):
    sid, P = r.source_id, r.P_days
    g = pd.read_csv(config.EPOCHS / f"{sid}_gaia_phot.csv")
    g = g[g.band == "G"]
    t0 = g.time_btjd.iloc[np.argmin(g.flux.to_numpy())]
    ph = lambda t: ((t - t0) / P + 0.25) % 1 - 0.25  # noqa: E731
    ax[0].plot(ph(g.time_btjd), g.flux / g.flux.median(), ".", ms=3)
    ax[0].set_title(f"{sid}  P={P:.5f} d  Gaia G (N={len(g)})", fontsize=8)
    tp = config.EPOCHS / f"{sid}_tess.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        ax[1].plot(ph(t.time_btjd), t.flux, ",", alpha=0.3)
        ax[1].set_ylim(np.percentile(t.flux, 0.2) - 0.02, np.percentile(t.flux, 99.8) + 0.02)
        ax[1].set_title(f"TESS ({t.sector.nunique()} sectors)", fontsize=8)
    rp = config.EPOCHS / f"{sid}_gaia_rv.csv"
    if rp.exists():
        v = pd.read_csv(rp)
        ax[2].plot(ph(v.time_btjd), v.rv1, "o", ms=3, label="primary")
        ax[2].plot(ph(v.time_btjd), v.rv2, "s", ms=3, label="secondary")
        ax[2].set_title("Gaia RVS epoch RVs", fontsize=8)
fig.tight_layout()
fig.savefig(config.RESULTS / "quicklook.png", dpi=110)
print(config.RESULTS / "quicklook.png")
