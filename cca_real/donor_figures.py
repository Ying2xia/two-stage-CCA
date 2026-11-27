"""Paired CCA accuracy figures for the donor experiment."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import gaussian_kde

from .cohort import VISITS, geo_hto_samples
from .geo import resolve_raw

PF = "#3A709F"
UNIFORM = "#BF7058"
INK = "#293947"
GRID = "#E1E7EC"


def training_recovery(fits, intervals, budgets, *, separate=False):
    grouped = fits.groupby(["fold", "B", "method"]).loss_joint.mean()
    means = grouped.unstack("method").reindex(columns=["PF", "U_B"])
    donors = sorted(means.index.get_level_values("fold").unique())
    medians = means.groupby("B").median().reindex(budgets)
    quartiles = means.groupby("B").quantile([0.25, 0.75])
    gains = (100 * (1 - means.PF / means.U_B.where(means.U_B.gt(0)))).unstack("B")
    gains = gains.reindex(index=donors, columns=budgets)
    ci = intervals[intervals.metric.eq("loss_joint")].set_index(["fold", "B"])
    x = np.array(budgets) / 1000
    if separate:
        loss_fig, curves = plt.subplots(figsize=(2.72, 2.48))
        gain_fig, reduction = plt.subplots(figsize=(3.66, 2.48))
        loss_fig.subplots_adjust(left=0.202, right=0.978, bottom=0.193, top=0.865)
        gain_fig.subplots_adjust(left=0.156, right=0.978, bottom=0.193, top=0.865)
    else:
        fig = plt.figure(figsize=(6.48, 2.82))
        gs = fig.add_gridspec(
            1, 2, width_ratios=[1, 1.36], left=0.095, right=0.978, bottom=0.175, top=0.79, wspace=0.44
        )
        curves = fig.add_subplot(gs[0])
        reduction = fig.add_subplot(gs[1])
        curves.set_title("(a) Training loss", loc="left", fontsize=9.8, weight="bold", pad=20)
        reduction.set_title("(b) Loss reduction", loc="left", fontsize=9.8, weight="bold", pad=20)
    curves.grid(axis="y", color=GRID, lw=0.6)
    for method, label, color, marker, ls in [
        ("PF", "PF", PF, "o", "-"),
        ("U_B", "Uniform", UNIFORM, "s", "--"),
    ]:
        lo = quartiles[method].xs(0.25, level=-1).reindex(budgets)
        hi = quartiles[method].xs(0.75, level=-1).reindex(budgets)
        curves.fill_between(x, lo, hi, color=color, alpha=0.13, lw=0, zorder=1)
        curves.plot(
            x,
            medians[method],
            ls=ls,
            marker=marker,
            lw=1.55,
            ms=4.4,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
        )
    curves.set_xticks(x, [f"{v:g}" for v in x])
    curves.set_xlabel("Total budget (thousands)")
    curves.set_ylabel("Joint subspace loss")
    curves.set_ylim(bottom=0)
    curves.yaxis.set_major_locator(MaxNLocator(nbins=5))
    curves.margins(x=0.075, y=0.13)
    curves.legend(
        loc="upper right", fontsize=7.6, handlelength=1.8, borderaxespad=0.1, labelspacing=0.4
    )
    reduction.grid(axis="y", color=GRID, lw=0.6)
    reduction.axhline(0, color="#909DA7", lw=0.75, zorder=1)
    styles = [
        ("#007D78", "o", "-"),
        ("#745AA7", "D", (0, (4, 2))),
        ("#BB671D", "^", (0, (5, 2, 1, 2))),
        ("#3A709F", "s", "-"),
        ("#AD5D72", "v", (0, (4, 2))),
    ]
    for i, budget in enumerate(budgets):
        color, marker, ls = styles[i % len(styles)]
        points = gains[budget]
        budget_ci = ci.reindex(pd.MultiIndex.from_product([donors, [budget]], names=ci.index.names))
        includes_zero = (budget_ci.lower.le(0) & budget_ci.upper.ge(0)).to_numpy()
        reduction.plot(donors, points, color=color, lw=1.5, ls=ls, marker=marker,
                       ms=4.4, mec="white", mew=0.5, label=rf"$B$ = {budget:,}")
        reduction.plot(points.index[includes_zero], points[includes_zero],
                       ls="none", marker=marker, ms=4.35, mfc="white", mec=color, mew=1, zorder=4)
    reduction.set_xticks(donors, [f"D{d}" for d in donors])
    reduction.set_xlabel("Held-out donor fold")
    reduction.set_ylabel("Training loss reduction")
    reduction.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    reduction.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    reduction.margins(x=0.045, y=0.11)
    if gains.min().min() >= 0:
        reduction.set_ylim(bottom=0)
    reduction.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=min(3, len(budgets)),
                     fontsize=7.4, handlelength=1.8, columnspacing=0.8, handletextpad=0.42,
                     borderaxespad=0)
    if separate:
        return loss_fig, gain_fig
    return fig


def cohort_composition(raw, cohort_table):
    """Show the original broad cell-type annotations by donor and visit."""
    paths = resolve_raw(raw)
    meta = pd.read_csv(paths["metadata"], usecols=["donor", "Batch", "time", "celltype.l1"], dtype=str)
    aligned = geo_hto_samples(paths["panel"], meta.donor, meta.Batch, meta.time)
    if aligned is None or aligned.hto.isna().any() or aligned.visit.lt(0).any():
        raise ValueError("Could not map all metadata records to donor visits")
    meta["visit"] = aligned.visit
    cohort = pd.read_csv(cohort_table).set_index("test_donor").sort_values("fold")
    donors = cohort.index
    expected = cohort[[f"day_{day}" for day in VISITS]].to_numpy()
    observed = pd.crosstab(meta.donor, meta.visit).reindex(index=donors, columns=VISITS)
    if len(meta) != expected.sum() or not np.array_equal(observed.to_numpy(), expected):
        raise ValueError("Cell counts in the metadata differ from the manuscript cohort")

    categories = {
        "Mono": ("Monocytes", "#285D7A"), "CD4 T": ("CD4 T cells", "#4D9E9B"),
        "CD8 T": ("CD8 T cells", "#8BBCCC"), "NK": ("NK cells", "#D7A25E"),
        "B": ("B cells", "#AF756D"), "other T": ("Other T cells", "#8F78A4"),
        "DC": ("Dendritic cells", "#9BA5AD"), "other": ("Other", "#DDE1E5"),
    }
    if meta["celltype.l1"].isna().any() or set(meta["celltype.l1"]) != set(categories):
        raise ValueError("Unexpected broad cell-type annotations")
    y = np.arange(len(donors))
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.color": INK}):
        fig, axes = plt.subplots(1, len(VISITS), sharey=True, figsize=(6.48, 2.56))
        fig.subplots_adjust(left=0.12, right=0.968, bottom=0.19, top=0.73, wspace=0.23)
        for ax, day in zip(axes, VISITS):
            day_meta = meta[meta.visit.eq(day)]
            shares = pd.crosstab(day_meta.donor, day_meta["celltype.l1"], normalize="index")
            shares = shares.reindex(index=donors, columns=list(categories), fill_value=0)
            left = np.zeros(len(donors))
            for category, (label, color) in categories.items():
                ax.barh(y, shares[category], left=left, height=0.68, color=color,
                        edgecolor="white", linewidth=0.4, label=label)
                left += shares[category].to_numpy()
            ax.set_title(f"Day {day}", color=INK, fontsize=9.1, weight="semibold", pad=6)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.tick_params(axis="both", length=0, pad=3, colors=INK, labelsize=7.8)
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0].set_yticks(y, donors)
        axes[0].invert_yaxis()
        axes[0].set_ylabel("Donor", color=INK, fontsize=8.5, labelpad=8)
        fig.supxlabel("Share of cells", x=0.544, y=0.026, fontsize=8.6)
        handles, labels = axes[0].get_legend_handles_labels()
        # Matplotlib lays out legend entries by column. Read the classes in bar order across rows.
        order = [0, 4, 1, 5, 2, 6, 3, 7]
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="upper center", bbox_to_anchor=(0.544, 0.995),
                   ncols=4, frameon=False, fontsize=8, handletextpad=0.5, handlelength=1.25,
                   columnspacing=1.6, borderaxespad=0)
    return fig


def heldout_association(fits, intervals, budget):
    """Show raw paired scores and the conditional precision of the paired mean."""
    subset = fits[fits.B.eq(budget)]
    pairs = subset.pivot(index=["fold", "rep"], columns="method", values="q_test")
    pairs = pairs.reindex(columns=["PF", "U_B"]).dropna().sort_index()
    stats = intervals[intervals.metric.eq("q_test") & intervals.B.eq(budget)].set_index("fold")
    donors = sorted(set(stats.index) | set(pairs.index.get_level_values("fold")))
    fig, (raw, delta) = plt.subplots(
        1, 2, figsize=(6.48, 3.23), sharey=True, gridspec_kw={"width_ratios": [1.13, 1]}
    )
    fig.subplots_adjust(left=0.095, right=0.983, bottom=0.17, top=0.80, wspace=0.16)
    raw.set_title("a   Held-out association", loc="left", fontsize=9.8, weight="bold", pad=11)
    delta.set_title("b   Paired method difference", loc="left", fontsize=9.8, weight="bold", pad=11)
    for ax in (raw, delta):
        ax.grid(axis="x", color=GRID, lw=0.55)
        ax.tick_params(axis="y", length=0)
    delta.axvline(0, color="#647380", lw=0.9, ls=(0, (3, 2)), zorder=1)
    plot_bounds = []
    for i, donor in enumerate(donors):
        if donor not in pairs.index.get_level_values("fold"):
            continue
        grp = pairs.xs(donor, level="fold")
        rng = np.random.default_rng([20261125, int(budget), int(donor), 1])
        jitter = rng.uniform(-0.082, 0.082, len(grp))
        for method, yoff, color in [("PF", -0.124, PF), ("U_B", 0.124, UNIFORM)]:
            raw.scatter(
                grp[method],
                i + yoff + jitter,
                s=3.3,
                alpha=0.38,
                color=color,
                edgecolors="none",
                zorder=2,
            )
            raw.plot(
                grp[method].mean(),
                i + yoff,
                marker="|",
                color=INK,
                markersize=4.7,
                markeredgewidth=1.0,
                ls="none",
                zorder=4,
            )
        differences = 1000 * (grp.PF - grp.U_B).to_numpy()
        if donor not in stats.index:
            continue
        row = stats.loc[donor]
        if int(row.n) != len(grp) or not np.isclose(
            differences.mean(), row["mean"] * 1000, atol=1e-7
        ):
            raise ValueError(f"Paired held-out records disagree for donor {donor}")
        level = i + 0.16
        if len(grp) > 1 and np.ptp(differences) > 0:
            rng = np.random.default_rng([20261125, int(budget), int(donor), 2])
            boot = np.empty(5000)
            for start in range(0, len(boot), 250):
                pick = rng.integers(0, len(grp), size=(250, len(grp)))
                boot[start : start + 250] = differences[pick].mean(axis=1)
            horizontal = np.linspace(boot.min(), boot.max(), 160)
            density = gaussian_kde(boot)(horizontal)
            top = level - 0.59 * density / density.max()
            delta.fill_between(horizontal, level, top, color="#C4D0DD", lw=0)
            delta.plot(horizontal, top, color="#869CB0", lw=0.65)
            plot_bounds.extend((boot.min(), boot.max()))
        lo, mid, hi = 1000 * row[["lower", "mean", "upper"]]
        delta.plot([lo, hi], [level, level], color=INK, lw=1.45, solid_capstyle="round", zorder=3)
        delta.plot(mid, level, "o", ms=3.7, color=INK, markeredgecolor="white", mew=0.46, zorder=4)
        plot_bounds.extend(v for v in (lo, mid, hi) if np.isfinite(v))
    raw.set_yticks(np.arange(len(donors)), [f"D{d}" for d in donors])
    raw.set_ylabel("Held-out donor", labelpad=4)
    raw.set_ylim(max(0.55, len(donors) - 0.48), -0.72)
    raw.set_xlabel(r"Canonical association $Q_{\mathrm{test}}$")
    raw.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    half = max((abs(v) for v in plot_bounds), default=1.0)
    half = max(half, 0.1) * 1.05
    delta.set_xlim(-half, half)
    delta.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
    delta.set_xlabel("PF − uniform  (×10⁻³)")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], ls="", marker="o", ms=4.5, color=c, label=t)
        for c, t in ((PF, "PF"), (UNIFORM, f"Uniform ({budget:,})"))
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.986, 0.992),
        ncol=2,
        handlelength=0.7,
        handletextpad=0.45,
        columnspacing=1.4,
        fontsize=7.7,
        borderaxespad=0,
    )
    return fig
