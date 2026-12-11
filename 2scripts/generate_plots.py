#!/usr/bin/env python3
"""
Generate publication-ready IEEEtran figures from raw_timings.csv.
Outputs vector PDFs (and 300-DPI PNGs) sized for IEEE two-column layout:
  - fig1_skitter_scaling.pdf        (double-column: \begin{figure*})
  - fig2_cross_dataset_scaling.pdf  (double-column: \begin{figure*})
  - fig3_algo_crossover.pdf         (single-column: \begin{figure})
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, FuncFormatter

# =============================================================================
# 1. IEEEtran Publication Styling
# =============================================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.2,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,   # Embed TrueType fonts
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE   = "#0072B2"   # BinSearch / Parallel
C_ORANGE = "#E69F00"   # MergeScan
C_GRAY   = "#707070"   # Static / Sequential
C_IDEAL  = "#888888"   # Ideal reference line

NAME_MAP = {
    "1datum/musae_chameleon_wikipedia_edges.txt": "musae-chameleon",
    "1datum/government_facebook_edges.txt":       "government-facebook",
    "1datum/ca-AstroPh.txt":                      "ca-AstroPh",
    "1datum/musae_git_edges.txt":                 "musae-github",
    "1datum/skitter.txt":                         "as-Skitter",
}

DATASET_ORDER = [
    "musae-chameleon",
    "government-facebook",
    "ca-AstroPh",
    "musae-github",
    "as-Skitter",
]

TRIANGLE_LABELS = {
    "musae-chameleon":     "343K tri.",
    "government-facebook": "524K tri.",
    "ca-AstroPh":          "1.35M tri.",
    "musae-github":        "524K tri.",
    "as-Skitter":          "28.8M tri.",
}

THREADS = [1, 2, 4, 8, 16, 32, 64, 96]


# =============================================================================
# 2. Safe CSV Loader (handles unquoted comma in "dynamic,64")
# =============================================================================
def load_timings(csv_path: str = "raw_timings.csv") -> pd.DataFrame:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        _header = f.readline()
        for lineno, raw in enumerate(f, start=2):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) == 7:
                dataset, method, threads, schedule, run, triangles, time_s = parts
            elif len(parts) == 8:
                dataset, method, threads, s1, s2, run, triangles, time_s = parts
                schedule = f"{s1},{s2}"
            else:
                raise ValueError(f"Line {lineno}: expected 7 or 8 fields, got {len(parts)}")
            rows.append({
                "Dataset": dataset,
                "Method": method,
                "Threads": int(threads),
                "Schedule": schedule,
                "Run": int(run),
                "Triangles": int(triangles),
                "Time_s": float(time_s),
            })
    df = pd.DataFrame(rows)
    df["Graph"] = df["Dataset"].map(NAME_MAP)
    if df["Graph"].isna().any():
        unknown = df.loc[df["Graph"].isna(), "Dataset"].unique()
        raise ValueError(f"Unmapped dataset names: {unknown}")
    return df


def compute_aggregates(df: pd.DataFrame):
    agg = df.groupby(["Graph", "Method", "Threads", "Schedule"], as_index=False).agg(
        median_s=("Time_s", "median"),
        p90_s=("Time_s", lambda x: np.percentile(x, 90)),
        triangles=("Triangles", "first"),
    )
    seq = agg[agg["Method"].isin(["seq_merge", "seq_bsearch"])].set_index(["Graph", "Method"])["median_s"]

    omp = agg[agg["Method"].isin(["omp_merge", "omp_bsearch"])].copy()
    omp["seq_ref"] = [
        seq.loc[(g, "seq_merge" if m == "omp_merge" else "seq_bsearch")]
        for g, m in zip(omp["Graph"], omp["Method"])
    ]
    omp["speedup"] = omp["seq_ref"] / omp["median_s"]
    omp["eff_pct"] = 100.0 * omp["speedup"] / omp["Threads"]
    return agg, seq, omp


def style_thread_axis(ax, xmax=125):
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.86, xmax)
    ax.xaxis.set_major_locator(FixedLocator(THREADS))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in THREADS]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="-")


def save_fig(fig, basename: str):
    fig.savefig(f"{basename}.pdf")
    fig.savefig(f"{basename}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {basename}.pdf and {basename}.png")


# =============================================================================
# 3. Fig. 1: as-Skitter Strong Scaling & Parallel Efficiency (Double Column)
# =============================================================================
def plot_fig1(omp: pd.DataFrame):
    sk = omp[omp["Graph"] == "as-Skitter"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"wspace": 0.24})

    series = [
        ("omp_bsearch", "dynamic,64", "BinSearch (dynamic,64)", C_BLUE,   "-",  "o"),
        ("omp_merge",   "dynamic,64", "MergeScan (dynamic,64)", C_ORANGE, "-",  "s"),
        ("omp_bsearch", "static",     "BinSearch (static)",     C_BLUE,   "--", "^"),
        ("omp_merge",   "static",     "MergeScan (static)",     C_GRAY,   ":",  "d"),
    ]

    ideal_x = np.array([1, 2, 4, 8, 16, 18.5])
    ax1.plot(ideal_x, ideal_x, color=C_IDEAL, linestyle="--", linewidth=1.0, zorder=1, label="Ideal")
    ax2.axhline(100.0, color=C_IDEAL, linestyle="--", linewidth=1.0, zorder=1)

    for method, sched, label, color, ls, marker in series:
        sub = sk[(sk["Method"] == method) & (sk["Schedule"] == sched)].sort_values("Threads")
        ax1.plot(sub["Threads"], sub["speedup"], color=color, linestyle=ls, marker=marker, label=label, zorder=3)
        ax2.plot(sub["Threads"], sub["eff_pct"], color=color, linestyle=ls, marker=marker, label=label, zorder=3)

    style_thread_axis(ax1, xmax=128)
    ax1.set_ylim(0, 18.5)
    ax1.set_xlabel("OpenMP Threads ($P$)")
    ax1.set_ylabel("Speedup $S(P)$")
    ax1.set_title("(a) Strong Scaling")
    ax1.annotate("16.5$\\times$", xy=(96, 16.53), xytext=(96, 17.35),
                 ha="center", fontsize=7.2, color=C_BLUE, fontweight="bold")
    ax1.annotate("3.9$\\times$", xy=(96, 3.93), xytext=(96, 4.75),
                 ha="center", fontsize=7.2, color=C_ORANGE, fontweight="bold")
    ax1.annotate("2.1$\\times$", xy=(96, 2.12), xytext=(90, 2.75),
                 ha="center", fontsize=7.0, color=C_BLUE)

    style_thread_axis(ax2, xmax=128)
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("OpenMP Threads ($P$)")
    ax2.set_ylabel("Parallel Efficiency $E(P)$ (%)")
    ax2.set_title("(b) Parallel Efficiency")
    ax2.annotate("80.3%", xy=(16, 80.31), xytext=(22, 86.0),
                 ha="left", fontsize=7.2, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.6))

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.45,
        handlelength=1.9,
    )

    save_fig(fig, "fig1_skitter_scaling")


# =============================================================================
# 4. Fig. 2: Cross-Dataset Strong Scaling under dynamic,64 (Double Column)
# =============================================================================
def plot_fig2(omp: pd.DataFrame):
    dyn = omp[omp["Schedule"] == "dynamic,64"]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.80), gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    axes_flat = axes.flatten()

    ylim_map = {
        "musae-chameleon":     7.5,
        "government-facebook": 16.5,
        "ca-AstroPh":          40.0,
        "musae-github":        40.0,
        "as-Skitter":          20.0,
    }

    for idx, graph in enumerate(DATASET_ORDER):
        ax = axes_flat[idx]
        sub = dyn[dyn["Graph"] == graph]
        bs = sub[sub["Method"] == "omp_bsearch"].sort_values("Threads")
        ms = sub[sub["Method"] == "omp_merge"].sort_values("Threads")

        ymax = ylim_map[graph]
        ideal_x = np.linspace(1, ymax, 50)
        ax.plot(ideal_x, ideal_x, color=C_IDEAL, linestyle="--", linewidth=0.9, label="Ideal linear", zorder=1)
        ax.plot(bs["Threads"], bs["speedup"], color=C_BLUE,   linestyle="-", marker="o", label="OMP-BinSearch", zorder=3)
        ax.plot(ms["Threads"], ms["speedup"], color=C_ORANGE, linestyle="-", marker="s", label="OMP-Merge",     zorder=3)

        style_thread_axis(ax, xmax=210)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{graph} ({TRIANGLE_LABELS[graph]})", pad=4)

        bs_96 = bs.loc[bs["Threads"] == 96, "speedup"].values[0]
        ms_96 = ms.loc[ms["Threads"] == 96, "speedup"].values[0]

        if graph == "musae-chameleon":
            ax.annotate(f"{bs_96:.1f}$\\times$", (96, bs_96), xytext=(4, 4), textcoords="offset points",
                        va="center", ha="left", fontsize=6.8, color=C_BLUE, fontweight="bold")
            ax.annotate(f"{ms_96:.1f}$\\times$", (96, ms_96), xytext=(4, -5), textcoords="offset points",
                        va="center", ha="left", fontsize=6.8, color=C_ORANGE, fontweight="bold")
        else:
            ax.annotate(f"{bs_96:.1f}$\\times$", (96, bs_96), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6.8, color=C_BLUE, fontweight="bold")
            ax.annotate(f"{ms_96:.1f}$\\times$", (96, ms_96), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6.8, color=C_ORANGE, fontweight="bold")

        if idx in (2, 3, 4):
            ax.set_xlabel("OpenMP Threads ($P$)")
        if idx in (0, 3):
            ax.set_ylabel("Speedup $S(P)$")

    leg_ax = axes_flat[5]
    leg_ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    leg_ax.legend(
        handles, labels,
        title="Schedule: dynamic,64",
        title_fontsize=8.0,
        loc="center",
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="#FAFAFA",
        fontsize=8.0,
        handlelength=2.2,
    )

    save_fig(fig, "fig2_cross_dataset_scaling")


# =============================================================================
# 5. Fig. 3: Algorithmic Crossover Diverging Log Bar Chart (Single Column)
# =============================================================================
def plot_fig3(agg: pd.DataFrame):
    seq_ratios = []
    par_ratios = []

    for g in DATASET_ORDER:
        sm = agg[(agg["Graph"] == g) & (agg["Method"] == "seq_merge")]["median_s"].values[0]
        sb = agg[(agg["Graph"] == g) & (agg["Method"] == "seq_bsearch")]["median_s"].values[0]
        bm = agg[(agg["Graph"] == g) & (agg["Method"] == "omp_merge")]["median_s"].min()
        bb = agg[(agg["Graph"] == g) & (agg["Method"] == "omp_bsearch")]["median_s"].min()
        seq_ratios.append(sm / sb)
        par_ratios.append(bm / bb)

    y = np.arange(len(DATASET_ORDER))
    h = 0.34

    fig, ax = plt.subplots(figsize=(3.5, 2.55))

    ax.barh(y - h / 2, [r - 1.0 for r in seq_ratios], left=1.0, height=h,
            color=C_GRAY, alpha=0.85, label="Sequential", zorder=3)
    ax.barh(y + h / 2, [r - 1.0 for r in par_ratios], left=1.0, height=h,
            color=C_BLUE, alpha=0.92, label="Best Parallel", zorder=3)

    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9, zorder=4)

    for i, (sr, pr) in enumerate(zip(seq_ratios, par_ratios)):
        if sr < 1.0:
            ax.text(sr * 0.90, y[i] - h / 2, f"{sr:.2f}$\\times$",
                    va="center", ha="right", fontsize=6.7, color="#444444")
        else:
            ax.text(sr * 1.10, y[i] - h / 2, f"{sr:.2f}$\\times$",
                    va="center", ha="left", fontsize=6.7, color="#444444")

        if pr < 1.0:
            ax.text(pr * 0.90, y[i] + h / 2, f"{pr:.2f}$\\times$",
                    va="center", ha="right", fontsize=6.7, color=C_BLUE, fontweight="bold")
        else:
            fmt = f"{pr:.1f}$\\times$" if pr >= 10 else f"{pr:.2f}$\\times$"
            ax.text(pr * 1.10, y[i] + h / 2, fmt,
                    va="center", ha="left", fontsize=6.7, color=C_BLUE, fontweight="bold")

    ax.set_xscale("log", base=10)
    ax.set_xlim(0.16, 95)
    ax.set_ylim(-0.6, len(DATASET_ORDER) - 0.10)
    ax.set_yticks(y)
    ax.set_yticklabels(DATASET_ORDER)

    ticks = [0.25, 0.5, 1, 2, 5, 10, 30]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}$\\times$"))
    ax.xaxis.set_minor_locator(FixedLocator([]))

    ax.set_xlabel("Runtime Ratio $T(\\mathrm{Merge}) / T(\\mathrm{BinSearch})$ [log scale]")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle="-", zorder=0)

    ax.text(0.88, len(DATASET_ORDER) - 0.28, "$\\leftarrow$ MergeScan",
            ha="right", va="bottom", fontsize=6.8, color="#555555", style="italic")
    ax.text(1.15, len(DATASET_ORDER) - 0.28, "BinSearch $\\rightarrow$",
            ha="left", va="bottom", fontsize=6.8, color=C_BLUE, style="italic")

    ax.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC", facecolor="white", fontsize=7.0)

    save_fig(fig, "fig3_algo_crossover")


def main():
    df = load_timings("raw_timings.csv")
    agg, _seq, omp = compute_aggregates(df)
    plot_fig1(omp)
    plot_fig2(omp)
    plot_fig3(agg)


if __name__ == "__main__":
    main()
