import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _phase(t, P, t0):
    return ((t - t0) / P + 0.25) % 1 - 0.25     # primary eclipse at 0, range [-0.25, 0.75)


def light_curves(fitter, p, path, label=""):
    n = len(fitter.phot)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 6), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    for j, s in enumerate(fitter.phot):
        ph = _phase(s.t, p["P"], p["t0"])
        mod = fitter.model_flux(p, s)
        tt = p["t0"] + p["P"] * np.linspace(-0.25, 0.75, 4000)
        ax, axr = axes[0, j], axes[1, j]
        ax.errorbar(ph, s.flux, s.err, fmt=".", ms=3, alpha=0.5, color="0.3", lw=0.5)
        pt = _phase(tt, p["P"], p["t0"])
        o = np.argsort(pt)
        ax.plot(pt[o], fitter.model_flux(p, s, tt)[o], "-", color="C3", lw=1)
        axr.errorbar(ph, s.flux - mod, s.err, fmt=".", ms=3, alpha=0.5, color="0.3", lw=0.5)
        axr.axhline(0, color="C3")
        ax.set_title(f"{label} {s.name} (N={len(s.t)})")
        ax.set_ylabel("relative flux")
        axr.set_ylabel("O - C")
        axr.set_xlabel("orbital phase")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def rv_curve(fitter, p, path, label=""):
    rv = fitter.rv
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    tt = p["t0"] + p["P"] * np.linspace(-0.25, 0.75, 1000)
    m1, m2 = fitter.model_rv(p, tt)
    ph_t = _phase(tt, p["P"], p["t0"])
    o = np.argsort(ph_t)
    ax.plot(ph_t[o], m1[o], color="C0")
    ax.plot(ph_t[o], m2[o], color="C1")
    v1, v2 = fitter.model_rv(p, rv.t)
    ph = _phase(rv.t, p["P"], p["t0"])
    sw = fitter.rv_swap_probability(p) > 0.5 if fitter.rv_allow_swaps else np.zeros(len(rv.t), bool)
    a1, e1 = np.where(sw, rv.rv2, rv.rv1), np.where(sw, rv.err2, rv.err1)   # relabelled
    a2, e2 = np.where(sw, rv.rv1, rv.rv2), np.where(sw, rv.err1, rv.err2)
    ax.errorbar(ph, a1, e1, fmt="o", ms=4, color="C0", label="primary")
    ax.errorbar(ph, a2, e2, fmt="s", ms=4, color="C1", label="secondary")
    if sw.any():
        ax.plot(np.r_[ph[sw], ph[sw]], np.r_[a1[sw], a2[sw]], "x", color="k", ms=7,
                label=f"Gaia labels swapped ({sw.sum()})")
    axr.errorbar(ph, a1 - v1, e1, fmt="o", ms=4, color="C0")
    axr.errorbar(ph, a2 - v2, e2, fmt="s", ms=4, color="C1")
    axr.axhline(0, color="0.4")
    ax.set_ylabel("RV [km/s]")
    axr.set_ylabel("O - C")
    axr.set_xlabel("orbital phase")
    ax.legend()
    ax.set_title(label)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def corner_plot(derived, path, keys=("M1", "M2", "R1", "R2", "inc_deg", "e")):
    import corner
    data = np.column_stack([derived[k] for k in keys])
    labels = [r"$M_1\,[M_\odot]$", r"$M_2\,[M_\odot]$", r"$R_1\,[R_\odot]$",
              r"$R_2\,[R_\odot]$", r"$i\,[^\circ]$", "e"]
    fig = corner.corner(data, labels=labels, quantiles=[0.16, 0.5, 0.84], show_titles=True,
                        title_fmt=".4f")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
