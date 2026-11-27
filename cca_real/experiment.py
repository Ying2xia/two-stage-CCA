"""Eight donor folds, paired repetitions, reference fits and fold checkpoints."""
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .cca import fallback
from .io_utils import publish_directory, read_json, write_json
from .metrics import held_out, participation, recovery, reference, stability
from .rcg import rcg
from .sampling import PILOT_RULE, MethodResult, pilot, poisson, scores
from .settings import MAIN, SMALL, SEED
from .sketches import srht
from .training import Training

RETENTION = ("PF", "U_B", "PL", "OF", "U_m")
FIT_COLUMNS = [
    "fold", "design", "m0_design", "m", "B", "m_over_N", "B_over_N", "rep", "method",
    "expected_pilot", "expected_final", "expected_sketch", "n_train", "k",
    "pilot_rule", "status", "regular", "loss_x", "loss_y", "loss_joint", "pilot_count", "final_count",
    "union_count", "sketch_rows", "pilot_fallback", "probability_min", "probability_max",
    "probability_sum", "floor_count", "certainty_count", "score_bytes", "iterations",
    "gradient_ratio", "cond_x", "cond_y", "squared_gap", "q_test", "test_status", "q_within",
    "within_status", "q_permutation_median", "q_within_minus_median", "method_feature_passes",
]
PART_COLUMNS = ["fold", "view", "rank", "feature_id", "feature_name", "method", "rep", "participation"]
PERM_COLUMNS = ["fold", "method", "rep", "shuffle", "q_within", "q_permuted"]
STABILITY_COLUMNS = ["fold", "method", "B", "reps_with_projectors", "n_failed", "mean_pair_loss", "jackknife_se"]
BUDGET_COLUMNS = ["fold", "design", "m0", "m", "B", "n_train", "m_over_N", "B_over_N", "status"]


def seed(*coordinates):
    return np.random.SeedSequence([SEED, *coordinates])


def rng(*coordinates):
    return np.random.default_rng(seed(*coordinates))


def run_method(method, t, design, m, uniforms, pilot_rng, sketch_rng):
    budget = design.m0 + m
    if method in ("PF", "PL"):
        pfit, include = pilot(t, design, pilot_rng)
        score, reason = scores(t, pfit, design.k, method)
        return poisson(t, design.k, m, uniforms, score=score, selected_pilot=include, fallback_reason=reason)
    if method == "U_B":
        return poisson(t, design.k, budget, uniforms)
    if method == "U_m":
        return poisson(t, design.k, m, uniforms)
    if method == "SRHT":
        return srht(t, design.k, budget, sketch_rng)
    if method == "RCG":
        return rcg(t, design.k, budget, sketch_rng)
    if method == "F":
        return MethodResult(t.fit(design.k), final_count=t.n, union_count=t.n)
    raise ValueError(f"Unexpected method {method}")


def repetition(t, design, m, fold, rep, oracle_scores, oracle_reason):
    parts = (1 if design.name == "main" else 2, fold, m, rep)
    uniforms = rng(*parts, 2).random(t.n)
    pfit, include = pilot(t, design, rng(*parts, 1))
    for method in design.methods():
        t.scans.clear()
        if method in ("PF", "PL"):
            score, reason = scores(t, pfit, design.k, method)
            result = poisson(t, design.k, m, uniforms, score=score, selected_pilot=include, fallback_reason=reason)
            t.scans["pilot"] = 1
        elif method == "OF":
            if oracle_scores is None and oracle_reason != "zero_scores":
                result = MethodResult(fallback(t.p, t.q, design.k, "oracle_unavailable"))
            else:
                result = poisson(t, design.k, m, uniforms, score=oracle_scores, fallback_reason=oracle_reason)
        else:
            sketch_key = 3 if method == "SRHT" else 4
            result = run_method(method, t, design, m, uniforms, None, rng(*parts, sketch_key))
        yield method, result, sum(t.scans.values())


def participation_targets(fold_dir, fit, k):
    targets = {}
    for view, cov, basis in (("rna", fit.moments.xx, fit.a), ("adt", fit.moments.yy, fit.b)):
        data = pd.read_csv(fold_dir / f"{view}_ranking.csv", dtype=str)
        values = participation(cov, basis[:, :k])
        top = sorted(range(len(values)), key=lambda i: (-values[i], data.iloc[i].feature_id.encode()))[:10]
        targets[view] = (cov, top, data.iloc[top])
    return targets


def participation_rows(targets, fit, k, fold, method, rep):
    rows = []
    if fit.regular:
        for view, basis in (("rna", fit.a), ("adt", fit.b)):
            cov, top, features = targets[view]
            values = participation(cov, basis[:, :k])[top]
            for rank, (row, value) in enumerate(zip(features.itertuples(index=False), values), start=1):
                rows.append((fold, view, rank, row.feature_id, row.feature_name, method, rep, value))
    return rows


def fold_experiment(payload):
    fold_dir, output, config, fold = payload
    with threadpool_limits(limits=1):
        _fold_experiment(Path(fold_dir), Path(output), config, fold)
    return fold


def _fold_experiment(fold_dir, output, config, fold):
    meta = read_json(fold_dir / "fold.json")
    records, parts, permutations, stability_rows, budgets = [], [], [], [], []
    designs = [config["main"], config["small"]]
    with publish_directory(output) as directory:
        for design in designs:
            sizes = [(m, design.m0 + m) for m in design.final_sizes]
            active = []
            for m, budget in sizes:
                n = meta["n_train"]
                status = meta["feature_status"]
                if status == "ok" and budget >= n:
                    status = "budget_not_below_training_size"
                if status == "ok":
                    active.append((m, budget))
                budgets.append((fold, design.name, design.m0, m, budget, n, m/n, budget/n, status))
            if not active:
                continue
            t = Training(fold_dir, design.p, design.q, config["block"])
            x = np.load(fold_dir / "test_rna.npy", mmap_mode="r")[:, :design.p]
            y = np.load(fold_dir / "test_adt.npy", mmap_mode="r")[:, :design.q]
            visits = np.load(fold_dir / "test_visit.npy")
            full = t.fit(design.k, full=True)
            ref = reference(full, design.k)
            is_main = design.name == "main"
            oracle, oracle_reason = scores(t, full, design.k, "OF") if is_main else (None, "")
            targets = participation_targets(fold_dir, full, design.k) if fold == 1 and is_main and ref else None
            perm_seed = seed(8, fold)

            def evaluate(method, result, rep, m, budget, scans):
                fit = result.fit
                k = design.k
                if method == "RCG" and fit.regular and full.status in ("cutoff_gap", "singular_marginal"):
                    fit = fallback(t.p, t.q, k, f"rcg_full_{full.status}")
                lx, ly, proj = recovery(ref, fit, k) if fit.status != "oracle_unavailable" else (np.nan, np.nan, None)
                if method == "F" and fit.regular:
                    lx = ly = 0.0
                within = is_main and (method == "F" or m == design.primary)
                permute = within and (method == "F" or (method in ("PF", "U_B") and rep == 1))
                eval_result, null = held_out(
                    fit, x, y, k, visits=visits if within else None,
                    permutation_seed=perm_seed if permute else None, permutations=config["permutations"],
                )
                for number, value in enumerate(null, 1):
                    permutations.append((fold, method, rep, number, eval_result["q_within"], value))
                if targets and within and method in ("F", "PF", "U_B"):
                    parts.extend(participation_rows(targets, fit, k, fold, method, rep))
                logs = vars(result).copy()
                del logs["fit"]
                if method == "OF" and oracle_reason and (not full.regular or oracle_reason != "zero_scores"):
                    logs["pilot_fallback"] = oracle_reason
                records.append({
                    "fold": fold, "design": design.name, "m0_design": design.m0, "m": m, "B": budget,
                    "m_over_N": m/t.n, "B_over_N": budget/t.n, "rep": rep, "method": method,
                    "expected_pilot": design.m0 if method in ("PF", "PL") else 0,
                    "expected_final": {"F": t.n, "U_B": budget, "RCG": t.n, "SRHT": 0}.get(method, m),
                    "expected_sketch": budget if method in ("SRHT", "RCG") else 0, "n_train": t.n, "k": k,
                    "pilot_rule": PILOT_RULE if method in ("PF", "PL") else "",
                    "status": fit.status, "regular": fit.regular, "loss_x": lx, "loss_y": ly,
                    "loss_joint": lx + ly, "cond_x": fit.cond_x, "cond_y": fit.cond_y,
                    "squared_gap": fit.gap, "method_feature_passes": scans, **logs, **eval_result,
                })
                return proj, fit.regular

            evaluate("F", MethodResult(full, final_count=t.n, union_count=t.n), 0, 0, 0, 1)
            for m, budget in active:
                completed, failures = defaultdict(list), defaultdict(int)
                reps = range(1, config["reps"] + 1)
                if config["jobs"] == 1:
                    reps = tqdm(reps, desc=f"D{fold}/{design.name}/B={budget}", leave=False)
                for rep in reps:
                    for method, result, scans in repetition(t, design, m, fold, rep, oracle, oracle_reason):
                        proj, regular = evaluate(method, result, rep, m, budget, scans)
                        if is_main and m == design.primary and method in RETENTION:
                            failures[method] += int(not regular)
                            if proj is not None:
                                completed[method].append(proj)
                if is_main and m == design.primary:
                    for method in RETENTION:
                        avg, se = stability(completed[method])
                        stability_rows.append((fold, method, budget, len(completed[method]), failures[method], avg, se))
        cols = [
            ("fits", records, FIT_COLUMNS), ("participation", parts, PART_COLUMNS),
            ("permutations", permutations, PERM_COLUMNS), ("stability", stability_rows, STABILITY_COLUMNS),
            ("budgets", budgets, BUDGET_COLUMNS),
        ]
        for name, data, columns in cols:
            pd.DataFrame(data, columns=columns).to_csv(directory / f"{name}.csv", index=False)


def run(folds, output, reps, permutations, block, jobs, selected_folds=None, main=MAIN, small=SMALL):
    folds = Path(folds).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection = selected_folds or list(range(1, 9))
    config = {"main": main, "small": small, "reps": reps, "permutations": permutations, "block": block, "jobs": jobs}
    manifest = {k: v for k, v in config.items() if k not in ("jobs", "main", "small")}
    manifest.update({d.name: {**vars(d), "final_sizes": list(d.final_sizes)} for d in (main, small)})
    manifest.update({"pilot_rule": PILOT_RULE, "fold_dir": str(folds), "seed": SEED, "feature_source": read_json(folds / "manifest.json")})
    path = output / "run.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Configuration changed. Use a new --out directory.")
    if not path.exists():
        write_json(path, manifest)
    tasks = [(folds / f"D{j}", output / f"D{j}", config, j)
             for j in selection if not (output / f"D{j}").exists()]
    if jobs == 1:
        for payload in tqdm(tasks, desc="Donor folds"):
            fold_experiment(payload)
    elif tasks:
        from .io_utils import single_thread_env
        os.environ.update(single_thread_env())
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            future = [pool.submit(fold_experiment, task) for task in tasks]
            for item in tqdm(as_completed(future), total=len(future), desc="Donor folds"):
                item.result()
