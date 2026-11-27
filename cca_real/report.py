"""Paper tables, paired Monte Carlo contrasts and Figures 3–5."""
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import BUDGET_COLUMNS, FIT_COLUMNS, PART_COLUMNS, PERM_COLUMNS, STABILITY_COLUMNS
from .io_utils import read_json, write_json
from .metrics import interval
from .sampling import PILOT_RULE

METHOD_ORDER = ("PF", "U_B", "PL", "SRHT", "OF", "U_m", "F", "RCG")


def collect(directory, name, columns):
    paths = sorted(directory.glob(f"D*/{name}.csv"))
    frames = [pd.read_csv(path, dtype={"feature_id": str, "feature_name": str}) for path in paths]
    nonempty = [frame for frame in frames if len(frame)]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=columns)


def paired(data, left, right, field):
    x = data[data.method.eq(left)].set_index("rep")[field]
    y = data[data.method.eq(right)].set_index("rep")[field]
    return x.subtract(y).dropna()


def paired_results(fits, main_m):
    rows = []
    for (fold, design, m, budget), frame in fits[fits.method.ne("F")].groupby(["fold", "design", "m", "B"]):
        criteria = [("PF", "U_B", "loss_joint"), ("PF", "PL", "loss_joint")]
        if design == "main":
            criteria.extend([("PF", "U_m", "loss_joint"), ("OF", "U_m", "loss_joint"), ("PF", "OF", "loss_joint")])
            if m == main_m:
                criteria.extend([("PF", "U_B", "q_test"), ("PF", "U_B", "q_within")])
        for lhs, rhs, field in criteria:
            values = interval(paired(frame, lhs, rhs, field))
            rows.append({"fold": fold, "design": design, "m": m, "B": budget,
                         "left": lhs, "right": rhs, "metric": field, **values})
    return pd.DataFrame(rows, columns=["fold", "design", "m", "B", "left", "right", "metric",
                                       "n", "mean", "lower", "upper"])


def main_summary(fits, main_m, folds):
    rows, methods = [], []
    ref = fits[(fits.design == "main") & fits.method.eq("F")]
    for fold in folds:
        f_fit = ref[ref.fold.eq(fold)]
        frame = fits[(fits.design == "main") & fits.m.eq(main_m) & fits.fold.eq(fold)]
        pf, uniform = [frame[frame.method.eq(method)].set_index("rep") for method in ("PF", "U_B")]
        common = pf.q_test.dropna().index.intersection(uniform.q_test.dropna().index)
        rows.append({
            "fold": fold, "loss_PF": pf.loss_joint.mean(), "loss_U_B": uniform.loss_joint.mean(),
            "Q_F": f_fit.q_test.mean(), "Q_PF_common": pf.loc[common, "q_test"].mean(),
            "Q_U_B_common": uniform.loc[common, "q_test"].mean(), "joint_evaluable": len(common),
            "PF_individual_available": pf.q_test.count(), "U_B_individual_available": uniform.q_test.count(),
            "PF_reps": len(pf), "U_B_reps": len(uniform),
            "full_condition_rna": f_fit.cond_x.mean(), "full_condition_adt": f_fit.cond_y.mean(),
            "full_squared_gap": f_fit.squared_gap.mean(),
        })
        for method in METHOD_ORDER:
            values = f_fit if method == "F" else frame[frame.method.eq(method)]
            methods.append({
                "fold": fold, "method": method, "runs": len(values), "L_X": values.loss_x.mean(),
                "L_Y": values.loss_y.mean(), "L_joint": values.loss_joint.mean(), "Q_test": values.q_test.mean(),
                "test_available": values.q_test.count(), "Q_within": values.q_within.mean(),
                "within_available": values.q_within.count(), "failures": int(values.regular.eq(False).sum()),
                "pilot_fallbacks": int(values.pilot_fallback.fillna("").ne("").sum()) if method in ("PF", "PL") else 0,
                "rcg_iteration_caps": int(values.status.eq("iteration_cap").sum()),
            })
    return pd.DataFrame(rows), pd.DataFrame(methods)


def main_cost(methods, timings, main_m, m0, cohort):
    rows = []
    summary_fields = ("fit_s", "end_to_end_s", "import_s", "external_eval_s", "training_preprocess_s",
                      "rss_mib", "temporary_disk_mib", "method_feature_passes", "preprocessing_view_passes",
                      "pilot_count", "final_count", "union_count", "score_bytes")
    train_counts = cohort.set_index("fold").n_train.to_dict()
    for row in methods.itertuples(index=False):
        if row.method in ("PF", "PL"):
            size = f"{m0} + {main_m}"
        elif row.method == "SRHT":
            size = f"{m0 + main_m} mixed"
        elif row.method in ("RCG", "F"):
            size = str(train_counts[row.fold])
        else:
            size = str(m0 + main_m if row.method == "U_B" else main_m)
        source = timings[(timings.fold == row.fold) & timings.method.eq(row.method)] if len(timings) else pd.DataFrame()
        costs = {
            f"{field}_{suffix}": source[field].quantile(prob) if len(source) else np.nan
            for field in summary_fields for suffix, prob in (("median", 0.5), ("p25", 0.25), ("p75", 0.75))
        }
        rows.append({"fold": row.fold, "method": row.method, "size": size, "L_X": row.L_X, "L_Y": row.L_Y,
                     "accuracy_runs": row.runs, "timed_runs": len(source),
                     "timed_failures": int(source.fit_regular.eq(False).sum()) if len(source) else 0,
                     "timed_rcg_caps": int(source.status.eq("iteration_cap").sum()) if len(source) else 0, **costs})
    return pd.DataFrame(rows)


def donor_summary(differences):
    fields = ["design", "B", "metric", "left", "right"]
    rows = []
    for key, frame in differences.groupby(fields):
        data = frame["mean"].dropna()
        rows.append(dict(zip(fields, key), donors=len(data), median=data.median(), minimum=data.min(), maximum=data.max()))
    return pd.DataFrame(rows, columns=fields + ["donors", "median", "minimum", "maximum"])


def aggregate_participation(parts):
    groups = ["fold", "view", "rank", "feature_id", "feature_name", "method"]
    if parts.empty:
        return pd.DataFrame(columns=groups + ["mean", "n"])
    result = (parts.groupby(groups, sort=False, as_index=False).participation.agg(mean="mean", n="count"))
    ids = result[result.method.eq("F")][groups[:-1]]
    expected = ids.merge(pd.DataFrame({"method": ["F", "PF", "U_B"]}), how="cross")
    result = expected.merge(result, on=groups, how="left")
    result["n"] = result.n.fillna(0).astype(int)
    return result


def report(run_dir, output, timing=None):
    run_dir, output = Path(run_dir), Path(output)
    manifest = read_json(run_dir / "run.json")
    if manifest.get("pilot_rule") != PILOT_RULE:
        raise ValueError("Report inputs must come from a final-stage-only run")
    m0, main_m = (manifest["main"][key] for key in ("m0", "primary"))
    fold_data = Path(manifest["fold_dir"])
    cohort = pd.read_csv(fold_data / "table5_cohort.csv", dtype={"test_donor": str, "reserved_donor": str})
    completed = sorted(int(folder.name[1:]) for folder in run_dir.glob("D[1-8]") if folder.is_dir())
    if not completed:
        raise ValueError("No completed donor folds to report")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("table5_cohort.csv", "donor_crosswalk.csv"):
        shutil.copyfile(fold_data / name, output / name)
    specs = {"fits": FIT_COLUMNS, "participation": PART_COLUMNS, "permutations": PERM_COLUMNS,
             "stability": STABILITY_COLUMNS, "budgets": BUDGET_COLUMNS}
    data = {key: collect(run_dir, key, cols) for key, cols in specs.items()}
    fits = data["fits"]
    differences = paired_results(fits, main_m)
    table6, methods = main_summary(fits, main_m, completed)
    timing_paths = sorted(Path(timing).glob("D[1-8].csv")) if timing else []
    if timing:
        benchmark_info = read_json(Path(timing) / "benchmark.json")
        if (str(fold_data.resolve()) != benchmark_info["folds"]
                or manifest.get("pilot_rule") != benchmark_info.get("pilot_rule")
                or manifest["main"] != benchmark_info["design"]
                or manifest["feature_source"] != benchmark_info["feature_source"]):
            raise ValueError("Benchmark and accuracy outputs used different fold data or design")
    timings = pd.concat([pd.read_csv(path) for path in timing_paths], ignore_index=True) if timing_paths else pd.DataFrame()
    parts = aggregate_participation(data["participation"])
    comparisons = {
        **data, "table6_primary": table6, "table7_accuracy_cost": main_cost(methods, timings, main_m, m0, cohort),
        "primary_all_methods": methods, "paired_intervals": differences, "donor_median_range": donor_summary(differences),
        "figure5_participation": parts,
        "within_visit_sizes": cohort[["fold", "day_0", "day_3", "day_7", "unknown_visit"]].assign(
            included_rows=lambda f: sum(f[col].where(f[col].ge(2), 0) for col in ("day_0", "day_3", "day_7"))),
        "within_visit_permutation_summary": fits.loc[fits.q_permutation_median.notna(),
            ["fold", "method", "rep", "q_within", "q_permutation_median", "q_within_minus_median"]],
        "small_target_summary": (fits[fits.design.eq("small")].groupby(["fold", "method"], as_index=False)
                                 .agg(L_X=("loss_x", "mean"), L_Y=("loss_y", "mean"),
                                      L_joint=("loss_joint", "mean"), Q_test=("q_test", "mean"),
                                      test_available=("q_test", "count"))),
    }
    write_json(output / "report.json", {"pilot_rule": PILOT_RULE})
    if timing_paths:
        comparisons["timings"] = timings
    for filename, frame in comparisons.items():
        frame.to_csv(output / f"{filename}.csv", index=False)
    draw(output, differences, parts, m0 + main_m,
         [m0 + m for m in manifest["main"]["final_sizes"]], feature_draws=data["participation"],
         fit_draws=fits[fits.design.eq("main")])


def draw(output, contrasts, parts, main_budget, all_budgets, feature_draws=None, fit_draws=None,
         *, split_features=False, split_recovery=False):
    """Draw donor contrasts and feature representation on their original measurement scales."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cca-real-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink = "#233746"
    teal = "#007C78"
    indigo = "#595C96"
    ochre = "#B46A24"
    grid = "#E0E7EA"
    zero = "#677C87"
    budgets = list(dict.fromkeys(sorted(all_budgets)))
    donors = np.arange(1, 9)
    primary = contrasts[contrasts.design.eq("main") & contrasts.left.eq("PF") & contrasts.right.eq("U_B")]
    style = {
        "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "stix",
        "axes.labelsize": 8.5, "axes.labelcolor": ink, "axes.edgecolor": "#AAB9BE",
        "axes.linewidth": 0.65, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.titlecolor": ink, "text.color": ink,
        "xtick.color": ink, "ytick.color": ink, "xtick.labelsize": 7.7, "ytick.labelsize": 7.7,
        "xtick.major.width": 0.6, "ytick.major.size": 0, "axes.axisbelow": True,
        "grid.color": grid, "grid.linewidth": 0.55, "legend.frameon": False,
        "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
    }

    def save(fig, stem):
        fig.savefig(output / f"{stem}.pdf")
        fig.savefig(output / f"{stem}.png", dpi=300)
        plt.close(fig)

    def save_features():
        if parts.empty:
            return
        figures = _feature_violins(parts, feature_draws, main_budget, separate=split_features)
        stem = "figure5_feature_participation"
        for suffix, fig in figures.items():
            save(fig, stem + suffix)

    with matplotlib.rc_context(style):
        if fit_draws is not None:
            from .donor_figures import heldout_association, training_recovery
            sampled = fit_draws[fit_draws.method.isin(["PF", "U_B"]) & fit_draws.B.isin(budgets)]
            if not sampled.empty:
                recovery = training_recovery(sampled, primary, budgets, separate=split_recovery)
                if split_recovery:
                    training_loss, loss_reduction = recovery
                    save(training_loss, "figure3_training_loss")
                    save(loss_reduction, "figure3_loss_reduction")
                else:
                    save(recovery, "figure3_training_recovery")
                save(heldout_association(sampled, primary, main_budget), "figure4_held_out_association")
                save_features()
                return
        # A shared loss axis compares both donors and budgets directly.
        fig, ax = plt.subplots(figsize=(6.45, 2.68))
        fig.subplots_adjust(left=.12, right=.985, bottom=.23, top=.85)
        ax.grid(axis="y")
        ax.axhline(0, color=zero, linewidth=1.05)
        losses = primary[primary.metric.eq("loss_joint")]
        colors = [teal, indigo, ochre, "#3477A2", "#7A5676"]
        shapes = ["o", "D", "^", "s", "v", "P", "X"]
        offsets = np.linspace(-.24, .24, len(budgets)) if len(budgets) > 1 else [0.]
        for j, (budget, offset) in enumerate(zip(budgets, offsets)):
            d = losses[losses.B.eq(budget)].set_index("fold").reindex(donors)
            x = donors + offset
            color = colors[j % len(colors)]
            ax.vlines(x, d.lower, d.upper, color=color, linewidth=1.05)
            ax.plot(x, d["mean"], linestyle="none", marker=shapes[j % len(shapes)],
                    markersize=4.4, color=color, label=f"{budget:,}", zorder=3)
        ax.set_xlim(.45, 8.55)
        ax.set_xticks(donors)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("Held-out donor", labelpad=4)
        ax.set_ylabel("Training loss difference\nPF − uniform", labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        ax.margins(y=.1)
        ax.legend(title="Total sampling budget", ncol=min(5, max(1, len(budgets))),
                  loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=7.7,
                  title_fontsize=7.7, handlelength=1.1, columnspacing=1.7,
                  handletextpad=.35, borderaxespad=0, labelspacing=.35)
        save(fig, "figure3_training_recovery")

        # Use one natural zero for a signed association difference, with units of 0.001.
        d = primary[primary.metric.eq("q_test") & primary.B.eq(main_budget)].set_index("fold").reindex(donors)
        fig, ax = plt.subplots(figsize=(5.60, 2.59))
        fig.subplots_adjust(left=.155, right=.973, bottom=.23, top=.96)
        ax.grid(axis="x")
        ax.axvline(0, color=zero, linewidth=1.05)
        lower, upper, mean = (1000 * d[k] for k in ["lower", "upper", "mean"])
        finite = np.abs(np.concatenate([lower, upper, mean]))
        limit = np.nanmax(finite) if np.isfinite(finite).any() else 1.
        limit = limit * 1.10 if limit > 0 else 1.
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 5, 10], symmetric=True))
        ax.hlines(donors, lower, upper, color=teal, linewidth=1.2)
        ax.plot(mean, donors, "o", color=teal, markersize=4.6, zorder=3)
        counts = d.n.fillna(0).astype(int)
        # Keep evaluable counts visible for data with incomplete held-out fits.
        labels = ([f"Donor {i}" for i in donors] if counts.nunique()==1 and counts.iloc[0]>0
                  else [f"Donor {i} ({int(counts.loc[i])})" for i in donors])
        ax.set_yticks(donors, labels)
        ax.tick_params(axis="y", pad=6)
        ax.set_ylim(8.65, .35)
        ax.set_xlabel("Held-out association difference, PF − uniform  (×10⁻³)", labelpad=4)
        save(fig, "figure4_held_out_association")

        save_features()


def _feature_violins(parts, feature_draws, main_budget, *, separate=False):
    """Compare the sampling distributions of feature R² with the full-data value."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    ink = "#262D36"
    muted = "#56616D"
    methods = [
        ("PF", -1, "#4E83B6", "#315E8B", "PF"),
        ("U_B", 1, "#E39A80", "#AD6655", f"Uniform ({main_budget:,})"),
    ]
    keys = ["view", "rank", "feature_id", "method"]
    values = {}
    if feature_draws is not None:
        sampled = feature_draws[feature_draws.method.isin(["PF", "U_B"])]
        for key, series in sampled.groupby(keys, observed=True).participation:
            values[key] = series.dropna().to_numpy()
    # One bandwidth in R² units across all features and both methods.
    variable = [v for v in values.values() if len(v)>1 and np.ptp(v)>0]
    bandwidth = (np.median([np.std(v, ddof=1) for v in variable]) *
                 np.median([len(v) for v in variable])**(-.2)) if variable else 0.

    views = ("rna", "adt")
    if separate:
        panels = [plt.subplots(figsize=(6.5, 1.9)) for _ in views]
        figures = {f"_{view}": fig for view, (fig, ax) in zip(views, panels)}
        for fig, ax in panels:
            fig.subplots_adjust(left=.105, right=.984, top=.805, bottom=.15)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.43))
        fig.subplots_adjust(left=.105, right=.984, top=.865, bottom=.084, hspace=.60)
        panels = [(fig, ax) for ax in axes]
        figures = {"": fig}
    for (_, ax), view, panel, title in zip(panels, views, ("a", "b"),
                                          ("RNA genes", "Surface proteins (ADT)")):
        table = parts[parts.view.eq(view)].pivot(index=["rank", "feature_id"],
                                                 columns="method", values="mean").sort_index()
        table = table.reindex(columns=["F", "PF", "U_B"])
        if not separate:
            ax.text(-.09, 1.11, panel, transform=ax.transAxes, fontweight="bold",
                    fontsize=12, color=ink, va="baseline")
            ax.set_title(title, loc="left", fontweight="bold", fontsize=10, color=ink, pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E7EBEE", linewidth=.52)
        ax.spines.bottom.set_color("#A7B2BC")
        ax.tick_params(axis="x", length=0, pad=4.8, labelcolor=ink, labelsize=8)
        ax.tick_params(axis="y", labelsize=7.7, colors=muted, pad=4)
        ax.set_ylabel(r"Feature $R^2$", color=ink, fontsize=8.7, labelpad=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        for j, ((rank, feature), row) in enumerate(table.iterrows()):
            halves = []
            for method, side, fill, edge, _ in methods:
                x = values.get((view, rank, feature, method), np.empty(0))
                if bandwidth>0 and len(x)>1 and np.ptp(x)>0:
                    y = np.linspace(x.min(), x.max(), 160)
                    density = np.exp(-.5 * ((y[:,None]-x[None,:])/bandwidth)**2).mean(axis=1)
                    halves.append((side, y, density, fill, edge))
            peak = max((density.max() for _,_,density,_,_ in halves), default=1.)
            for side, y, density, fill, edge in halves:
                outer = j + side * .425 * density / peak
                ax.fill_betweenx(y, j, outer, facecolor=fill, edgecolor="none", zorder=2)
                ax.plot(outer, y, color=edge, lw=.55, zorder=2.1)
            for method, side, _, edge, _ in methods:
                if np.isfinite(row[method]):
                    ax.plot([j+.085*side, j+.28*side], [row[method]]*2,
                            color=edge, lw=1.55, solid_capstyle="round", zorder=4)
            if np.isfinite(row.F):
                ax.plot(j, row.F, "o", mfc="white", mec=ink, ms=3.7, mew=.85, zorder=5)
        ax.set_xlim(-.62, max(.62, len(table)-.38))
        ax.margins(y=.09)
        ax.set_xticks(np.arange(len(table)), table.index.get_level_values("feature_id"))
    legend = [Patch(facecolor=fill, edgecolor=edge, linewidth=.55, label=label)
              for _, _, fill, edge, label in methods]
    legend.append(Line2D([], [], ls="", marker="o", mfc="white", mec=ink, ms=4.2, label="Full-data fit"))
    for fig in figures.values():
        fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.985,.993), ncol=3,
                   fontsize=8.15, handlelength=1.25, handleheight=.9, handletextpad=.5,
                   columnspacing=1.35, borderaxespad=0)
    return figures
