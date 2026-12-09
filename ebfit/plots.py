import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _phase(t, P, t0):
    return ((t - t0) / P + 0.25) % 1 - 0.25     # primary eclipse at 0, range [-0.25, 0.75)


def band_view(fitter, p, band):
    """All sets of one band on a common scale, for plotting many sectors at once.

    Each set's data are divided by its own baseline (normalisation, or the
    eclipse-window polynomials) and shifted by the difference between its
    eclipse model and that of a reference set (the largest), i.e. shown as if
    observed with the reference set's J and l3. Residuals are unchanged.
    Returns (t, y, resid, set index per point, reference set, sets)."""
    sets = [s for s in fitter.phot if s.band == band]
    ref = max(sets, key=lambda s: len(s.t))
    ts, ys, rs, ks = [], [], [], []
    for i, s in enumerate(sets):
        m0, base = fitter.components(p, s)
        y = s.flux / base
        m_ref = m0 if s is ref else fitter.eclipse_model(p, ref, s.t)
        ts.append(s.t)
        rs.append(y - m0)
        ys.append(y - m0 + m_ref)
        ks.append(np.full(len(s.t), i))
    return (np.concatenate(ts), np.concatenate(ys), np.concatenate(rs), np.concatenate(ks),
            ref, sets)


def _title(label, band, sets, ref):
    if len(sets) == 1:
        return f"{label} {sets[0].name} (N={len(sets[0].t)})"
    return (f"{label} {band}: {len(sets)} sets combined (N={sum(len(s.t) for s in sets)}), "
            f"shown with {ref.name}'s J, l3")


def _binned(x, y, edges):
    nb = len(edges) - 1
    b = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    ok_in = (x >= edges[0]) & (x <= edges[-1])
    b, y = b[ok_in], y[ok_in]
    n = np.bincount(b, minlength=nb)[:nb]
    mu = np.bincount(b, y, nb)[:nb] / np.maximum(n, 1)
    sd = np.sqrt(np.maximum(np.bincount(b, y**2, nb)[:nb] / np.maximum(n, 1) - mu**2, 0))
    return 0.5 * (edges[1:] + edges[:-1]), mu, sd, n


def light_curves(fitter, p, path, label=""):
    """Phase-folded photometry and model, one column per band (all of a band's
    sets combined, see band_view), normalised flux."""
    bands = list(dict.fromkeys(s.band for s in fitter.phot))
    n = len(bands)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 6), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    for j, b in enumerate(bands):
        t, y, r, _, ref, sets = band_view(fitter, p, b)
        ph = _phase(t, p["P"], p["t0"])
        ax, axr = axes[0, j], axes[1, j]
        dense = len(t) > 5000
        kw = dict(ms=1, alpha=0.15) if dense else dict(ms=3, alpha=0.6)
        ax.plot(ph, y, ".", color="0.3", **kw)
        axr.plot(ph, r, ".", color="0.3", **kw)
        if dense:          # binned, so the residual structure is visible under the scatter
            xb, mu, _, nb = _binned(ph, r, np.linspace(-0.25, 0.75, 401))
            axr.plot(xb[nb > 3], mu[nb > 3], ".", color="C0", ms=3)
        tt = p["t0"] + p["P"] * np.linspace(-0.25, 0.75, 4000)
        pt = _phase(tt, p["P"], p["t0"])
        o = np.argsort(pt)
        ax.plot(pt[o], fitter.eclipse_model(p, ref, tt)[o], "-", color="C3", lw=1)
        axr.axhline(0, color="C3")
        ax.set_title(_title(label, b, sets, ref), fontsize=9)
        ax.set_ylabel("normalised flux")
        axr.set_ylabel("O - C")
        axr.set_xlabel("orbital phase")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _eclipse_windows(fitter, p, s):
    """Phase centres and half-widths of the two eclipses, from the model."""
    pt = np.linspace(-0.25, 0.75, 20001)
    m = fitter.eclipse_model(p, s, p["t0"] + p["P"] * pt)
    m = m / np.max(m)
    out = []
    for name, lo, hi in (("primary", -0.25, 0.25), ("secondary", 0.25, 0.75)):
        sel = (pt >= lo) & (pt < hi)
        inecl = sel & (m < 1 - 1e-5)
        if inecl.sum() < 2:
            continue
        c = 0.5 * (pt[inecl].min() + pt[inecl].max())   # mid-eclipse, also for flat bottoms
        out.append((name, c, max(np.ptp(pt[inecl]) / 2, 1e-3)))
    return out


def eclipse_zoom(fitter, p, path, label="", min_points=2000, nbins=60, max_set_lines=40):
    """Zoom on each eclipse of each densely sampled band (all its sets
    combined, see band_view), with binned residuals: shape errors (limb
    darkening, radii, spots) show up here and are invisible in the full-phase
    plot. Thin coloured lines: binned residuals of each set separately."""
    bands = [b for b in dict.fromkeys(s.band for s in fitter.phot)
             if sum(len(s.t) for s in fitter.phot if s.band == b) >= min_points]
    if not bands:
        return
    fig, axes = plt.subplots(2 * len(bands), 2, figsize=(11, 5.5 * len(bands)), squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 2] * len(bands), hspace=0.08))
    for i, b in enumerate(bands):
        t, y, res, kset, ref, sets = band_view(fitter, p, b)
        ph = _phase(t, p["P"], p["t0"])
        for name, c, hw in _eclipse_windows(fitter, p, ref)[:2]:
            j = 0 if name == "primary" else 1
            x = (ph - c + 0.5) % 1 - 0.5
            win = np.abs(x) < 1.6 * hw
            ax, axr = axes[2 * i, j], axes[2 * i + 1, j]
            ax.plot(x[win], y[win], ".", ms=1, alpha=0.2, color="0.4")
            xx = np.linspace(-1.6 * hw, 1.6 * hw, 800)
            ax.plot(xx, fitter.eclipse_model(p, ref, p["t0"] + p["P"] * (xx + c)), color="C3", lw=1)
            edges = np.linspace(-1.6 * hw, 1.6 * hw, nbins + 1)
            if 1 < len(sets) <= max_set_lines:
                cmap = plt.get_cmap("viridis")
                for k in range(len(sets)):
                    sel = win & (kset == k)
                    mid, mu, _, n = _binned(x[sel], res[sel], edges)
                    ok = n > 2
                    axr.plot(mid[ok], 1e3 * mu[ok], "-", lw=0.6, alpha=0.5,
                             color=cmap(k / max(len(sets) - 1, 1)))
            mid, mu, sd, n = _binned(x[win], res[win], edges)
            ok = n > 2
            axr.errorbar(mid[ok], 1e3 * mu[ok], 1e3 * sd[ok] / np.sqrt(n[ok]), fmt="o", ms=3,
                         color="C0", zorder=5)
            axr.axhline(0, color="C3")
            for v in (-hw, hw):
                ax.axvline(v, color="0.8", lw=0.5)
                axr.axvline(v, color="0.8", lw=0.5)
            ttl = sets[0].name if len(sets) == 1 else f"{b} ({len(sets)} sets)"
            ax.set_title(f"{label} {ttl}: {name} (phase {c % 1:.4f})", fontsize=9)
            ax.set_xticklabels([])
            axr.set_xlabel("phase from mid-eclipse")
            axr.set_ylabel("binned O-C [ppt]")
            ax.set_ylabel("normalised flux")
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
    if fitter.rv_outliers:   # measurements more likely outliers than not
        po = fitter.rv_outlier_probability(p)
        o1 = np.where(sw, po[:, 1], po[:, 0]) > 0.5      # relabelled like a1, a2
        o2 = np.where(sw, po[:, 0], po[:, 1]) > 0.5
        n = o1.sum() + o2.sum()
        if n:
            kw = dict(ls="none", marker="o", ms=12, mfc="none", mec="red", mew=1.5)
            ax.plot(np.r_[ph[o1], ph[o2]], np.r_[a1[o1], a2[o2]],
                    label=f"likely outlier ({n})", **kw)
            axr.plot(np.r_[ph[o1], ph[o2]], np.r_[(a1 - v1)[o1], (a2 - v2)[o2]], **kw)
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
