"""Run with python -m cca_real."""
import argparse

from .settings import PERMUTATIONS, REPS, TIMING_REPS


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Enter an integer greater than zero")
    return n


def fold_ids(value):
    ids = sorted(set(map(int, value.split(","))))
    if not ids or ids[0] < 1 or ids[-1] > 8:
        raise argparse.ArgumentTypeError("Fold indices must be in 1,...,8")
    return ids


def main():
    parser = argparse.ArgumentParser(prog="python -m cca_real", description="GSE164378 Section 4 reproduction")
    sub = parser.add_subparsers(dest="action", required=True)
    download = sub.add_parser("download", help="Download the eight official GEO companion files")
    download.add_argument("--raw", default="data/raw")
    prepare = sub.add_parser("prepare", help="Pair cells, audit the cohort and build sparse on-disk counts")
    prepare.add_argument("--raw", default="data/raw")
    prepare.add_argument("--cohort", default="data/cohort")
    prepare.add_argument("--entries", type=positive, default=1_000_000)
    for name in ("cell-column", "donor-column", "visit-column", "sample-column", "controls", "crosswalk"):
        prepare.add_argument(f"--{name}")
    features = sub.add_parser("features", help="Select features in training donors and freeze transformations")
    features.add_argument("--cohort", default="data/cohort")
    features.add_argument("--fold-data", default="data/folds")
    features.add_argument("--block", type=positive, default=1024)
    for name, help_text in (("run", "Run the accuracy study"), ("benchmark", "Run serial fresh-process timing")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--fold-data", default="data/folds")
        cmd.add_argument("--out", default=f"results/{name}")
        cmd.add_argument("--folds", type=fold_ids, help="Comma-separated donor fold numbers")
        cmd.add_argument("--block", type=positive, default=4096)
        cmd.add_argument("--reps", type=positive, default=REPS if name == "run" else TIMING_REPS)
        if name == "run":
            cmd.add_argument("--permutations", type=positive, default=PERMUTATIONS)
            cmd.add_argument("--jobs", type=positive, default=1)
    report = sub.add_parser("report", help="Export Tables 5–7, Figures 3–5 and diagnostics")
    report.add_argument("--run", default="results/run")
    report.add_argument("--timing")
    report.add_argument("--out", default="results/report")
    demo = sub.add_parser("demo", help="Verify the entire pipeline on synthetic input")
    demo.add_argument("--out", default="demo_output")
    demo.add_argument("--jobs", type=positive, default=1)
    args = parser.parse_args()
    if args.action == "download":
        from .geo import download
        download(args.raw)
    elif args.action == "prepare":
        from .cohort import prepare
        prepare(args)
    elif args.action == "features":
        from .features import make_folds
        make_folds(args.cohort, args.fold_data, args.block)
    elif args.action == "run":
        from .experiment import run
        run(args.fold_data, args.out, args.reps, args.permutations, args.block, args.jobs, args.folds)
    elif args.action == "benchmark":
        from .benchmark import benchmark
        benchmark(args.fold_data, args.out, args.reps, args.block, args.folds)
    elif args.action == "report":
        from .report import report
        report(args.run, args.out, args.timing)
    elif args.action == "demo":
        from .demo import demo
        demo(args.out, args.jobs)


if __name__ == "__main__":
    main()
