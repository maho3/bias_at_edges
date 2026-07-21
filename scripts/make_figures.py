"""Generate every figure used in the README. Writes figures/*.jpg at dpi=150.

Run:  python scripts/make_figures.py
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from truncnorm_bias import posterior_median, delta_med, posterior_grid  # noqa: E402

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)

# Consistent demo case for the abstract figures.
A, B, s = 0.0, 10.0, 1.0
m = (A + B) / 2.0

# Muted palette.
C_DATA = "#4c72b0"
C_MED = "#c44e52"
C_ACCENT = "#55a868"
C_GREY = "#666666"

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path))


def fig01():
    """Truncated posterior at three data locations, with the median displacement."""
    xs = [A + 0.5 * s, m, B - 0.5 * s]
    titles = [r"$x = A + 0.5\,s$", r"$x = m$", r"$x = B - 0.5\,s$"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, x, title in zip(axes, xs, titles):
        y, dens = posterior_grid(x, A, B, s)
        yfull = np.linspace(A - 2, B + 2, 800)
        ax.plot(yfull, norm.pdf((yfull - x) / s) / s, "--", color=C_GREY,
                lw=1.3, label="untruncated")
        ax.fill_between(y, dens, color=C_DATA, alpha=0.30)
        ax.plot(y, dens, color=C_DATA, lw=1.3)
        med = float(posterior_median(x, A, B, s))
        ax.axvline(x, color=C_GREY, lw=1.2, ls=":")
        ax.axvline(med, color=C_MED, lw=1.6)
        ax.axvspan(A - 2, A, color="0.85", zorder=0)
        ax.axvspan(B, B + 2, color="0.85", zorder=0)
        ymax = dens.max()
        ax.annotate("", xy=(med, ymax * 1.05), xytext=(x, ymax * 1.05),
                    arrowprops=dict(arrowstyle="->", color=C_MED, lw=1.6))
        ax.set_title(title)
        ax.set_xlabel(r"$y$")
        ax.set_xlim(A - 2, B + 2)
    axes[0].set_ylabel("posterior density")
    axes[0].plot([], [], color=C_GREY, ls=":", label=r"data $x$")
    axes[0].plot([], [], color=C_MED, label="median")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[2].legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5),
                   fontsize=8, frameon=True, framealpha=0.95, edgecolor="0.7")
    save(fig, "fig01_truncated_posterior.jpg")


def fig02():
    """Properties of Phi that drive the sign and oddness of the bias."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    z = np.linspace(-4, 4, 400)
    ax = axes[0]
    ax.plot(z, norm.cdf(z), color=C_DATA, lw=1.8)
    ax.axhline(0.5, color=C_GREY, ls=":", lw=1)
    ax.axvline(0.0, color=C_GREY, ls=":", lw=1)
    ax.plot(0, 0.5, "o", color=C_MED)
    ax.annotate(r"$\Phi(0)=\frac{1}{2}$", (0.2, 0.54), fontsize=9)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$\Phi(z)$")
    ax.set_title("(a) increasing and bounded")

    x = np.linspace(A, B, 400)
    u = (A - x) / s
    v = (B - x) / s
    ax = axes[1]
    ax.plot(x, norm.cdf(u) + norm.cdf(v), color=C_DATA, lw=1.8)
    ax.axhline(1.0, color=C_GREY, ls=":", lw=1)
    ax.axvline(m, color=C_MED, ls="--", lw=1.3)
    ax.annotate(r"$x=m$", (m + 0.15, 0.15), fontsize=9, color=C_MED)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\Phi(u)+\Phi(v)$")
    ax.set_title("(b) sign rule: crossing at $m$")

    p = np.linspace(0.001, 0.999, 400)
    ax = axes[2]
    ax.plot(p, norm.ppf(p), color=C_DATA, lw=1.8, label=r"$\Phi^{-1}(p)$")
    ax.plot(p, -norm.ppf(1 - p), "--", color=C_MED, lw=1.6,
            label=r"$-\Phi^{-1}(1-p)$")
    ax.set_xlabel(r"$p$")
    ax.set_ylabel(r"$\Phi^{-1}(p)$")
    ax.set_title("(c) oddness ingredient")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    save(fig, "fig02_phi_shape.jpg")


def fig03():
    """The Step 2 construction: median as the midpoint of the endpoints in probability space."""
    x = A + 0.5 * s
    u = (A - x) / s
    v = (B - x) / s
    pmid = (norm.cdf(u) + norm.cdf(v)) / 2.0
    med = float(posterior_median(x, A, B, s))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    y, dens = posterior_grid(x, A, B, s)
    ax.fill_between(y, dens, color=C_DATA, alpha=0.30)
    ax.plot(y, dens, color=C_DATA, lw=1.5)
    ax.axvline(med, color=C_MED, lw=1.6, label="median")
    ax.axvline(x, color=C_GREY, ls=":", lw=1.2, label=r"data $x$")
    ax.set_xlabel(r"$y$")
    ax.set_ylabel("posterior density")
    ax.set_title("posterior in $y$-space")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    yy = np.linspace(A, B, 400)
    ax.plot(yy, norm.cdf((yy - x) / s), color=C_DATA, lw=1.8)
    ax.axhline(norm.cdf(u), color=C_GREY, ls="--", lw=1)
    ax.axhline(norm.cdf(v), color=C_GREY, ls="--", lw=1)
    ax.axhline(pmid, color=C_ACCENT, ls="-", lw=1.2)
    ax.annotate(r"$\Phi(u)$", (B, norm.cdf(u)), fontsize=9, va="bottom", ha="right")
    ax.annotate(r"$\Phi(v)$", (A, norm.cdf(v)), fontsize=9, va="top", ha="left")
    ax.annotate("midpoint", (A, pmid), fontsize=9, va="bottom", ha="left", color=C_ACCENT)
    # dotted pull-back path from the midpoint level down to the median.
    ax.plot([A, med], [pmid, pmid], ":", color=C_MED, lw=1.3)
    ax.plot([med, med], [0, pmid], ":", color=C_MED, lw=1.3)
    ax.plot(med, pmid, "o", color=C_MED)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(r"$\Phi((y-x)/s)$")
    ax.set_title("probability space")
    ax.set_ylim(0, 1)
    save(fig, "fig03_probability_space.jpg")


def fig04():
    """h(x) = Delta_med/s, its zero at m, and the visual proof of oddness."""
    x = np.linspace(A - 2 * s, B + 2 * s, 600)
    h = delta_med(x, A, B, s) / s
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, h, color=C_DATA, lw=1.8, label=r"$h(x)$")
    ax.plot(x, -delta_med(2 * m - x, A, B, s) / s, "--", color=C_MED, lw=1.5,
            label=r"$-h(2m-x)$")
    ax.axhline(0, color=C_GREY, lw=0.8)
    ax.axvline(m, color=C_GREY, ls=":", lw=1)
    ax.fill_between(x, 0, h, where=(h > 0), color=C_ACCENT, alpha=0.20)
    ax.annotate(r"$h>0$", (A + 0.3, 0.25), fontsize=10, color=C_ACCENT)
    ax.annotate(r"zero at $x=m$", (m + 0.15, -0.35), fontsize=9, color=C_GREY)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$h(x) = \Delta_{\rm med}/s$")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "fig04_h_function.jpg")


def fig05(rng):
    """Closed-form bias curve with Monte Carlo verification."""
    y = np.linspace(A, B, 400)
    d = delta_med(y, A, B, s)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(y, d, color=C_DATA, lw=1.8, label="closed form")

    ypts = np.linspace(A, B, 15)
    ndraw = 200_000
    mc = []
    for yv in ypts:
        x = rng.normal(yv, s, size=ndraw)
        med_est = np.median(posterior_median(x, A, B, s))
        mc.append(med_est - yv)
    ax.plot(ypts, mc, "o", color=C_MED, ms=5, label="Monte Carlo")

    ax.axhline(0, color=C_GREY, lw=0.8)
    ax.axhline(0.6745 * s, color=C_ACCENT, ls=":", lw=1.2)
    ax.annotate(r"$0.6745\,s$ at the wall", (m, 0.6745 * s + 0.02),
                fontsize=9, color=C_ACCENT, ha="center")
    ax.set_xlabel(r"true $y$")
    ax.set_ylabel(r"$\Delta_{\rm med}(y)$")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "fig05_bias_curve.jpg")


def fig06():
    """Log-y decay of the single-wall bias with the far-wall approximation."""
    t = np.linspace(0, 5, 400)
    # single lower wall: A=0, upper wall at infinity.
    exact = delta_med(t, 0.0, 1e9, 1.0)
    approx = np.sqrt(np.pi / 2) * norm.cdf(-t)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(t, exact, color=C_DATA, lw=1.8, label="exact")
    ax.semilogy(t, approx, "--", color=C_MED, lw=1.5,
                label=r"$\sqrt{\pi/2}\,\Phi(-t)$")
    for tv in (1, 2, 3):
        dv = float(delta_med(tv, 0.0, 1e9, 1.0))
        ax.axvline(tv, color=C_GREY, ls=":", lw=1)
        ax.annotate(rf"$t={tv}$: {dv:.3g}$\,s$", (tv + 0.05, dv * 1.4),
                    fontsize=8, color=C_GREY)
    ax.set_xlabel(r"$t = (y - A)/s$")
    ax.set_ylabel(r"$\Delta_{\rm med}/s$")
    ax.set_ylim(1e-5, 1)
    ax.legend(fontsize=9, frameon=False)
    save(fig, "fig06_decay.jpg")


def verify():
    """Asserts required by CLAUDE.md: monotonicity (Step 5) and oddness (Step 4)."""
    xs = np.linspace(A - 6 * s, B + 6 * s, 200_000)
    pm = posterior_median(xs, A, B, s)
    assert np.all(np.diff(pm) > 0), "posterior_median not strictly increasing"
    h = delta_med(xs, A, B, s) / s
    hodd = -delta_med(2 * m - xs, A, B, s) / s
    assert np.max(np.abs(h - hodd)) < 1e-10, "h(2m-x)+h(x) not zero"
    # Reference table (Step 7), single lower wall.
    ref = {0: 0.6745, 0.5: 0.3969, 1: 0.2002, 2: 0.0285, 3: 0.00169, 4: 0.00004}
    for tv, expect in ref.items():
        got = float(delta_med(tv, 0.0, 1e9, 1.0))
        assert abs(got - expect) < 5e-5, f"table mismatch at t={tv}: {got} vs {expect}"
    print("verification asserts passed")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    verify()
    fig01()
    fig02()
    fig03()
    fig04()
    fig05(rng)
    fig06()
    print("all figures written")
