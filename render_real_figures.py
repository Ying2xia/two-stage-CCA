"""Render the GSE164378 figures from a final-only report and budget grid."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd

from cca_real.io_utils import read_json
from cca_real.report import draw
from cca_real.sampling import PILOT_RULE
from cca_real.settings import MAIN

BUDGETS = (7000, 11000, 19000)


def render(report, budget_grid, output, raw):
    if read_json(report / "report.json").get("pilot_rule") != PILOT_RULE:
        raise ValueError("Use a report from a final-only donor run")
    fits = pd.read_csv(budget_grid / "budget_replicates.csv.gz")
    fits = fits[fits.m0.eq(MAIN.m0) & fits.B.isin(BUDGETS) & fits.method.isin(["PF", "U_B"])]
    if fits.empty or not fits.loc[fits.method.eq("PF"), "pilot_rule"].eq(PILOT_RULE).all():
        raise ValueError("Use budget results from the final-only PF design")
    counts = fits.groupby(["fold", "B", "method"]).rep.nunique()
    if (len(counts) != 8 * len(BUDGETS) * 2 or counts.nunique() != 1 or counts.min() < 2
            or fits.duplicated(["fold", "B", "method", "rep"]).any()):
        raise ValueError("A complete paired budget grid for all eight donors is required")

    intervals = pd.read_csv(budget_grid / "budget_fold_contrasts.csv")
    intervals = intervals[intervals.m0.eq(MAIN.m0) & intervals.B.isin(BUDGETS)
                          & intervals.comparator.eq("U_B")]
    intervals = intervals.rename(columns={"endpoint": "metric", "delta": "mean"}).assign(
        design="main", left="PF", right="U_B", n=int(counts.iloc[0]),
    )
    feature_means = pd.read_csv(report / "figure5_participation.csv")
    feature_draws = pd.read_csv(report / "participation.csv")
    names = {
        "figure3_training_loss": "ch4_training_loss",
        "figure3_loss_reduction": "ch4_loss_reduction",
        "figure5_feature_participation_rna": "ch4_participation_rna",
        "figure5_feature_participation_adt": "ch4_participation_adt",
    }
    with TemporaryDirectory() as folder:
        plots = Path(folder)
        draw(plots, intervals, feature_means, MAIN.m0 + MAIN.primary, BUDGETS,
             feature_draws=feature_draws, fit_draws=fits, split_features=True, split_recovery=True)
        if raw is not None:
            from matplotlib import pyplot as plt

            from cca_real.donor_figures import cohort_composition

            fig = cohort_composition(raw, report / "table5_cohort.csv")
            fig.savefig(plots / "cohort_composition.pdf")
            fig.savefig(plots / "cohort_composition.png", dpi=300)
            plt.close(fig)
            names["cohort_composition"] = "ch4_cohort_composition"
        output.mkdir(parents=True, exist_ok=True)
        for source, target in names.items():
            for extension in ("pdf", "png"):
                shutil.copyfile(plots / f"{source}.{extension}", output / f"{target}.{extension}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--budget-grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="Include the cohort-composition figure using the GEO files")
    render(**vars(parser.parse_args()))
