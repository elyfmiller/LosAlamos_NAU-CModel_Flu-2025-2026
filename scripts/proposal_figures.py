"""
Publication-quality UQ + MCMC diagnostic figures for the FluSight grant proposal.
(Los Alamos / NAU "CModel" influenza forecasting pipeline, PyBNF adaptive MCMC.)

For a chosen state and a finished PyBNF adaptive-MCMC run directory, generates:

  1. <STATE>_UQ_forecast.png  - posterior-predictive uncertainty fan across the
                                season + the 4-week-ahead forecast
  2. <STATE>_trace.png        - per-parameter MCMC trace plots (+ log-posterior)
  3. <STATE>_convergence.png  - log-posterior trace, running mean, ACF, ESS
  4. <STATE>_posterior.png    - marginal posterior densities (median, 95% CrI,
                                MLE, prior bounds)
  5. <STATE>_corner.png       - pairwise joint posteriors (corner plot)

Inputs (standard PyBNF outputs under <run_dir>/Results/A_MCMC/Runs/):
  traj_noise_<STATE>_fluH_weekly_chain_0.txt  posterior-predictive trajectories
  combined_params.txt                          parameter chain (after burn-in)
  scores_0.txt                                 full-chain log-posterior trace

Run:  ./.venv/bin/python scripts/proposal_figures.py
"""
import os
import sys

# Make the repo-root config importable so paths aren't machine-specific.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import (
    PROJECT_ROOT, BNG_COMMAND, MODEL_DIR, CONF_DIR, EXP_DIR, RESULTS_DIR, DATA_DIR,
)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
from datetime import timedelta

# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
OUTDIR = os.path.join(PROJECT_ROOT, "proposal_figures")
HDATA  = os.path.join(PROJECT_ROOT, "040826_Hdata.csv")  # full-season truth
SEASON_W0 = pd.Timestamp("2025-06-27")   # calendar date of model week index 0

# ---- worked example: Virginia, real-time forecast from the Jan-22 run ----
STATE, ABBREV = "Virginia", "VA"
# Archived one-off PyBNF run used for the proposal's worked example; it has no
# clean mapping in the public repo. Point this at the run directory you want to
# plot (e.g. a finished run under RESULTS_DIR).
RUN_DIR  = os.path.join(PROJECT_ROOT, "results_old", "Virginia")  # Jan-22 run
REF_DATE = "2026-01-24"            # forecast reference date
SHOW_FUTURE = True                 # overlay later-observed truth (verification)
XSTART = "2025-11-01"              # trim flat pre-season for the forecast figure

# Free-parameter display labels. Chain column order is fixed by combined_params.txt:
#   [b0, gamma, mult, r, t0, b1, t1].  Priors and MLE are read per-run (below).
PARAM_LABEL = {
    "b0__FREE":    r"$\beta_0$  transmission (phase 1)",
    "b1__FREE":    r"$\beta_1$  transmission (phase 2)",
    "t0__FREE":    r"$t_0$  onset offset (weeks)",
    "t1__FREE":    r"$t_1$  phase-1 duration (weeks)",
    "gamma__FREE": r"$\gamma$  recovery rate",
    "mult__FREE":  r"mult  data scaling",
    "r__FREE":     r"$r$  neg-binomial dispersion",
}
PLOT_ORDER = ["b0__FREE", "b1__FREE", "t0__FREE", "t1__FREE",
              "gamma__FREE", "mult__FREE", "r__FREE"]

NAVY, RED, ORANGE, GREY = "#0b3d91", "#d62728", "#b0651a", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12.5, "axes.labelsize": 11.5,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.9,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- #
#  Data loading
# --------------------------------------------------------------------------- #
def load_truth(abbrev):
    df = pd.read_csv(HDATA, low_memory=False)
    s = df[df["Geographic aggregation"] == abbrev][
        ["Week Ending Date", "Total Influenza Admissions"]].copy()
    s["date"] = pd.to_datetime(s["Week Ending Date"]) - timedelta(days=1)
    s["val"] = pd.to_numeric(
        s["Total Influenza Admissions"].astype(str).str.replace(",", ""),
        errors="coerce")
    s = s[(s["date"] >= SEASON_W0) & (s["val"].notna())].sort_values("date")
    s["week"] = ((s["date"] - SEASON_W0).dt.days / 7).round().astype(int)
    return s.set_index("week")["val"].to_dict()


def load_run(run_dir, state):
    runs = os.path.join(run_dir, "Results", "A_MCMC", "Runs")
    traj = np.genfromtxt(
        os.path.join(runs, f"traj_noise_{state}_fluH_weekly_chain_0.txt"))
    chain = np.genfromtxt(os.path.join(runs, "combined_params.txt"), skip_header=1)
    header = [str(h) for h in np.genfromtxt(
        os.path.join(runs, "combined_params.txt"), max_rows=1, dtype=str)]
    scores = np.genfromtxt(os.path.join(runs, "scores_0.txt"))
    return traj, chain, header, scores


def load_priors(run_dir, state):
    """Parse uniform_var prior ranges from the run's saved .conf."""
    conf = os.path.join(run_dir, "Results", f"{state}.conf")
    priors = {}
    with open(conf) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("uniform_var"):
                _, rhs = line.split("=", 1)
                name, lo, hi = rhs.split()
                priors[name] = (float(lo), float(hi))
    return priors


def load_mle(run_dir, state):
    """Best-fit (lowest-objective) parameters from sorted_params_final.txt."""
    path = os.path.join(run_dir, "Results", "sorted_params_final.txt")
    with open(path) as fh:
        hdr = fh.readline().lstrip("#").split()
        vals = fh.readline().split()
    row = dict(zip(hdr, vals))
    return {k: float(row[k]) for k in row if k.endswith("__FREE")}


def acf_fft(x, maxlag):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n].real
    a /= a[0]
    return a[:maxlag + 1]


def ess(x):
    a = acf_fft(x, len(x) - 1)
    s = 0.0
    for k in range(1, len(a)):
        if a[k] < 0.05:
            break
        s += a[k]
    return len(x) / (1 + 2 * s)


# --------------------------------------------------------------------------- #
#  Figure 1 — UQ forecast fan
# --------------------------------------------------------------------------- #
def fig_uq(traj, truth, out, show_future=False, title=None, ref_label=None,
           context=None, xstart=None):
    ncol = traj.shape[1]
    obs_n = ncol - 4
    dates = [SEASON_W0 + timedelta(weeks=int(w)) for w in range(ncol)]
    pis = [(0.025, 0.975, "95%"), (0.05, 0.95, "90%"),
           (0.10, 0.90, "80%"), (0.25, 0.75, "50%")]
    shades = ["#cfe3f5", "#a9cdec", "#7fb3e0", "#4f90cf"]
    median = np.quantile(traj, 0.5, axis=0)
    state_disp = STATE.replace("_", " ")

    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    ax.axvspan(dates[obs_n - 1], dates[-1], color="#fff3e0", zorder=0)
    for (lo, hi, lab), c in zip(pis, shades):
        ax.fill_between(dates, np.quantile(traj, lo, axis=0),
                        np.quantile(traj, hi, axis=0), color=c, lw=0,
                        zorder=2, label=f"{lab} prediction interval")
    ax.plot(dates, median, color=NAVY, lw=2.0, zorder=4, label="posterior median")

    obs_w = [w for w in range(obs_n) if w in truth]
    ax.scatter([SEASON_W0 + timedelta(weeks=int(w)) for w in obs_w],
               [truth[w] for w in obs_w], s=27, facecolor="black",
               edgecolor="white", linewidth=0.4, zorder=6,
               label="observed (through forecast date)" if show_future
               else "observed admissions")

    if show_future:
        fut = [w for w in range(obs_n, ncol) if w in truth]
        if fut:
            ax.scatter([SEASON_W0 + timedelta(weeks=int(w)) for w in fut],
                       [truth[w] for w in fut], s=90, marker="*",
                       facecolor="#d62728", edgecolor="black", linewidth=0.5,
                       zorder=7, label="observed after forecast (verification)")

    ax.set_ylim(bottom=0)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.07)          # headroom for the label
    ymax = ax.get_ylim()[1]
    ax.axvline(dates[obs_n - 1], color=ORANGE, ls="--", lw=1.3, zorder=5)
    mid_fc = dates[obs_n - 1] + (dates[-1] - dates[obs_n - 1]) / 2
    ax.text(mid_fc, ymax * 0.97, "4-week forecast", color=ORANGE, fontsize=9.5,
            va="top", ha="center", fontweight="bold")

    ax.set_xlabel("Week ending date")
    ax.set_ylabel("Weekly influenza hospital admissions")
    deftitle = (f"{state_disp} — Real-Time 4-Week Forecast with Verification"
                if show_future else
                f"{state_disp} — 2025–26 Influenza Season: "
                f"Posterior-Predictive Fit & 4-Week Forecast")
    ax.set_title(title or deftitle, fontweight="bold", pad=22)
    ref = ref_label or REF_DATE
    ctx = context or (
        f"Forecast issued {ref} (data through forecast date) · later-observed "
        f"truth overlaid for verification" if show_future else
        f"Adaptive-MCMC posterior predictive · {traj.shape[0]:,} samples · "
        f"negative-binomial observation")
    ax.text(0.5, 1.018, ctx, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9, color="#555555")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.margins(x=0.01)
    if xstart is not None:
        ax.set_xlim(left=pd.Timestamp(xstart))
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="upper left", fontsize=9, framealpha=0.95,
              edgecolor="#cccccc")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  Figure 2 — trace plots
# --------------------------------------------------------------------------- #
def fig_trace(chain, header, scores, out):
    idx = {p: header.index(p) for p in PLOT_ORDER}
    it = np.arange(chain.shape[0])
    fig, axes = plt.subplots(4, 2, figsize=(13, 11))
    axes = axes.ravel()
    for k, p in enumerate(PLOT_ORDER):
        ax = axes[k]
        c = chain[:, idx[p]]
        ax.plot(it, c, lw=0.3, color=NAVY, alpha=0.8)
        ax.axhline(np.median(c), color=RED, lw=1.1, ls="--")
        lo, hi = np.percentile(c, [2.5, 97.5])
        ax.axhspan(lo, hi, color=RED, alpha=0.07)
        ax.set_title(PARAM_LABEL[p])
        ax.set_xlabel("iteration (after burn-in)")
        ax.margins(x=0)
    # 8th panel: log-posterior trace (post burn-in, aligned with parameter chain)
    ax = axes[7]
    n_disc = len(scores) - chain.shape[0]
    sp = np.where(np.isfinite(scores[n_disc:]), scores[n_disc:], np.nan)
    ax.plot(np.arange(len(sp)), sp, lw=0.3, color="#2c7a3f", alpha=0.85)
    ax.axhline(np.nanmedian(sp), color=RED, lw=1.1, ls="--")
    ax.set_title("log-posterior (unnormalised)")
    ax.set_xlabel("iteration (after burn-in)")
    ax.margins(x=0)
    fig.suptitle(f"{STATE} — MCMC Trace Plots (chain after burn-in; "
                 f"red dashed = median, band = 95% CrI)",
                 fontweight="bold", y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  Figure 3 — convergence diagnostics
# --------------------------------------------------------------------------- #
def fig_convergence(chain, header, scores, out):
    idx = {p: header.index(p) for p in PLOT_ORDER}
    fig = plt.figure(figsize=(13, 9.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.22)

    n_disc = len(scores) - chain.shape[0]
    sc = np.where(np.isfinite(scores), scores, np.nan)   # mask -inf rejections

    # (a) full log-posterior trace, burn-in shaded
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(np.arange(len(sc)), sc, lw=0.3, color=NAVY, alpha=0.8)
    fin = sc[np.isfinite(sc)]
    ylo, yhi = np.percentile(fin, 0.5), fin.max()
    ax.set_ylim(ylo - 0.10 * (yhi - ylo), yhi + 0.15 * (yhi - ylo))
    ax.axvspan(0, n_disc, color=GREY, alpha=0.16)
    ax.text(n_disc / 2, ax.get_ylim()[1], "burn-in\n+ adaptive\n(discarded)",
            ha="center", va="top", fontsize=8.5, color="#444444")
    map_i = int(np.nanargmax(sc))
    ax.scatter([map_i], [sc[map_i]], s=45, color=RED, zorder=5,
               label=f"MAP = {sc[map_i]:.1f}")
    ax.set_title("(a)  Log-posterior trace (full chain)")
    ax.set_xlabel("iteration"); ax.set_ylabel("log-posterior (unnormalised)")
    ax.legend(fontsize=9, loc="lower right")

    # (b) running mean of log-posterior (post burn-in) -> stationarity
    ax = fig.add_subplot(gs[0, 1])
    sp = sc[n_disc:]
    finite = np.isfinite(sp)
    run = np.nancumsum(np.where(finite, sp, 0.0)) / np.maximum(np.cumsum(finite), 1)
    ax.plot(np.arange(len(sp)), run, color="#2c7a3f", lw=1.6)
    ax.axhline(np.nanmean(sp), color=RED, ls="--", lw=1.0,
               label=f"chain mean = {np.nanmean(sp):.1f}")
    ax.set_title("(b)  Running mean of log-posterior")
    ax.set_xlabel("iteration (after burn-in)")
    ax.set_ylabel("cumulative mean"); ax.legend(fontsize=9)

    # (c) autocorrelation per parameter
    ax = fig.add_subplot(gs[1, 0])
    maxlag = 250
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(PLOT_ORDER)))
    for p, col in zip(PLOT_ORDER, cmap):
        a = acf_fft(chain[:, idx[p]], maxlag)
        ax.plot(np.arange(maxlag + 1), a, color=col, lw=1.4,
                label=PARAM_LABEL[p].split("  ")[0])
    ax.axhline(0, color="k", lw=0.6); ax.axhline(0.05, color=GREY, ls=":", lw=0.9)
    ax.set_title("(c)  Autocorrelation function")
    ax.set_xlabel("lag"); ax.set_ylabel("autocorrelation")
    ax.legend(fontsize=8.5, ncol=2)

    # (d) effective sample size per parameter
    ax = fig.add_subplot(gs[1, 1])
    labels = [PARAM_LABEL[p].split("  ")[0] for p in PLOT_ORDER]
    vals = [ess(chain[:, idx[p]]) for p in PLOT_ORDER]
    bars = ax.barh(labels, vals, color=NAVY, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() * 1.02, b.get_y() + b.get_height() / 2,
                f"{v:.0f}", va="center", fontsize=9)
    ax.set_title(f"(d)  Effective sample size  (of {chain.shape[0]:,} draws)")
    ax.set_xlabel("ESS"); ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18); ax.grid(axis="y", visible=False)

    fig.suptitle(f"{STATE} — MCMC Convergence Diagnostics",
                 fontweight="bold", y=0.985)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  Figure 4 — marginal posterior densities
# --------------------------------------------------------------------------- #
def fig_posterior(chain, header, priors, mle, out):
    idx = {p: header.index(p) for p in PLOT_ORDER}
    fig, axes = plt.subplots(4, 2, figsize=(13, 12))
    axes = axes.ravel()
    for k, p in enumerate(PLOT_ORDER):
        ax = axes[k]
        c = chain[:, idx[p]]
        lo, hi = c.min(), c.max()
        pad = 0.12 * (hi - lo + 1e-9)
        xs = np.linspace(lo - pad, hi + pad, 400)
        ax.hist(c, bins=45, density=True, color="#9ecae1",
                edgecolor="white", linewidth=0.3, alpha=0.9)
        try:
            ax.plot(xs, gaussian_kde(c)(xs), color=NAVY, lw=2.0)
        except Exception:
            pass
        med = np.median(c)
        q025, q975 = np.percentile(c, [2.5, 97.5])
        ax.axvspan(q025, q975, color=NAVY, alpha=0.10)
        ax.axvline(med, color=NAVY, lw=1.6, label=f"median {med:.3g}")
        ax.axvline(mle[p], color=RED, lw=1.4, ls=":", label=f"MLE {mle[p]:.3g}")
        # show a prior bound if it sits inside / near the plotted range
        plo, phi = priors[p]
        for b in (plo, phi):
            if xs[0] - pad <= b <= xs[-1] + pad:
                ax.axvline(b, color="#444444", lw=1.2, ls="--")
                ax.text(b, ax.get_ylim()[1] * 0.92, " prior\n bound",
                        fontsize=7.5, color="#444444", va="top")
        ax.set_title(PARAM_LABEL[p])
        ax.set_ylabel("density")
        ax.set_xlabel(f"95% CrI [{q025:.3g}, {q975:.3g}]   ·   prior "
                      f"[{plo:g}, {phi:g}]", fontsize=8.5)
        ax.legend(fontsize=8.5, loc="upper left")
    axes[-1].axis("off")
    fig.suptitle(f"{STATE} — Marginal Posterior Parameter Distributions",
                 fontweight="bold", y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  Figure 5 — corner plot (pairwise joint posteriors)
# --------------------------------------------------------------------------- #
def fig_corner(chain, header, out):
    from matplotlib.ticker import MaxNLocator
    from matplotlib.colors import PowerNorm
    idx = [header.index(p) for p in PLOT_ORDER]
    short = [PARAM_LABEL[p].split("  ")[0] for p in PLOT_ORDER]
    n = len(PLOT_ORDER)
    data = chain[:, idx]
    med = np.median(data, axis=0)
    cmap = plt.cm.Blues.copy()
    cmap.set_under("white")

    fig, axes = plt.subplots(n, n, figsize=(16, 16))
    fig.subplots_adjust(wspace=0.07, hspace=0.07)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:                                  # diagonal: marginal
                ax.hist(data[:, i], bins=35, color="#7fb3e0",
                        edgecolor="white", linewidth=0.2)
                ax.axvline(med[i], color=RED, lw=1.4)
                ax.set_yticks([])
            elif i > j:                                 # lower: 2-D density
                ax.hist2d(data[:, j], data[:, i], bins=34, cmap=cmap,
                          norm=PowerNorm(0.5, vmin=0.5))  # sqrt for contrast
                ax.axvline(med[j], color=RED, lw=0.7, alpha=0.55)
                ax.axhline(med[i], color=RED, lw=0.7, alpha=0.55)
                ax.xaxis.set_major_locator(MaxNLocator(3))
                ax.yaxis.set_major_locator(MaxNLocator(3))
            else:                                       # upper: correlation
                rho = np.corrcoef(data[:, j], data[:, i])[0, 1]
                ax.set_facecolor(plt.cm.RdBu_r((rho + 1) / 2))
                ax.text(0.5, 0.5, f"{rho:+.2f}", ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="white" if abs(rho) > 0.45 else "#222222",
                        transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
            # edge labels / ticks only
            if i == j:
                ax.xaxis.set_major_locator(MaxNLocator(3))
            if i == n - 1:                              # bottom row -> x labels
                ax.set_xlabel(short[j], fontsize=13, labelpad=6)
                for t in ax.get_xticklabels():
                    t.set_rotation(45); t.set_ha("right"); t.set_fontsize(9)
            elif i >= j:
                ax.set_xticklabels([])
            if j == 0 and i > 0:                         # left col -> y labels
                ax.set_ylabel(short[i], fontsize=13, labelpad=6)
                ax.tick_params(labelsize=9)
            elif i != j:
                ax.set_yticklabels([])
    fig.suptitle(f"{STATE} — Joint Posterior Distribution (corner plot)",
                 fontweight="bold", y=0.925, fontsize=16)
    fig.text(0.5, 0.905, "lower triangle: pairwise density (red = median)   ·   "
             "diagonal: marginal posterior   ·   upper triangle: Pearson "
             "correlation", ha="center", fontsize=11, color="#555555")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    truth = load_truth(ABBREV)
    traj, chain, header, scores = load_run(RUN_DIR, STATE)
    priors = load_priors(RUN_DIR, STATE)
    mle = load_mle(RUN_DIR, STATE)
    print(f"{STATE}: traj {traj.shape}, chain {chain.shape}, scores {scores.shape}")

    fig_uq(traj, truth, os.path.join(OUTDIR, f"{STATE}_UQ_forecast.png"),
           show_future=SHOW_FUTURE, ref_label=REF_DATE, xstart=XSTART)
    fig_trace(chain, header, scores, os.path.join(OUTDIR, f"{STATE}_trace.png"))
    fig_convergence(chain, header, scores,
                    os.path.join(OUTDIR, f"{STATE}_convergence.png"))
    fig_posterior(chain, header, priors, mle,
                  os.path.join(OUTDIR, f"{STATE}_posterior.png"))
    fig_corner(chain, header, os.path.join(OUTDIR, f"{STATE}_corner.png"))
    print("done.")
