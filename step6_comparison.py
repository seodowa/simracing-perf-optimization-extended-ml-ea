"""
Step 6 - Experimental comparison and statistical analysis (Section III.H)
and the coaching targets (Section III.G.7).

    H.1  30 paired seeds x 2 fitness functions = 60 GA runs
    H.2  re-scoring of every best lap by the chained surrogate model,
         overstatement gap of the independent runs
    H.3  lap-time comparison: Wilcoxon signed-rank, rank-biserial effect size,
         a difference counts only if significant AND |median| exceeds epsilon
    H.4  target comparison: one Wilcoxon test per gene, Holm adjustment,
         heat map of median differences / Fast-lap IQR
    H.5  uncertainty band: ten fold models as judges, H.3 rule in each
    H.6  plausibility_checks: best laps against the recorded limits of the
         training laps, and the gain over the initial population
    H.7  scoring_on_recorded_laps: both fitness functions scored on recorded
         Fast-cluster test laps and compared with the recorded lap times
    G.7  coaching targets relative to the Fast-cluster training median
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

import config as cfg
from step1_preprocessing import to_lap_array
from step5_ga_fitness import CoupledFitness, IndependentFitness, run_and_rescore

VARIANTS = ("coupled", "independent")


# ---------------------------------------------------------------------------
# H.1  Runs (in parallel worker processes)
# ---------------------------------------------------------------------------
_WORKER = {}


def _init_worker(surrogate, scaler, fast_ref, generations, guard, initial_pool, closure):
    surrogate.set_threads(1)
    _WORKER.update(surrogate=surrogate, scaler=scaler, fast_ref=fast_ref,
                   generations=generations, guard=guard, initial_pool=initial_pool,
                   closure=closure)


def _run_one(task):
    variant, seed = task
    return run_and_rescore(variant, seed, _WORKER["surrogate"], _WORKER["scaler"],
                           _WORKER["fast_ref"], _WORKER["generations"],
                           guard=_WORKER["guard"], initial_pool=_WORKER["initial_pool"],
                           closure=_WORKER["closure"])


def run_all(surrogate, scaler, fast_ref, n_seeds=cfg.N_SEEDS,
            generations=cfg.GA_GENERATIONS, n_jobs=cfg.N_JOBS, log=print,
            guard=None, initial_pool=None, closure=None, variants=VARIANTS):
    """
    Run the given variants (default: both) with the same seeds. Returns a list
    of run results. guard: a SupportGuard or None; initial_pool: scaled genes
    of recorded laps to start from (training laps in Section H, the driver's
    own laps in the prototype, G.8), or None for a uniform random start.
    """
    seeds = list(range(cfg.FIRST_SEED, cfg.FIRST_SEED + n_seeds))
    tasks = [(variant, seed) for seed in seeds for variant in variants]
    workers = os.cpu_count() if n_jobs in (-1, None) else max(1, n_jobs)

    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(surrogate, scaler, fast_ref, generations,
                                       guard, initial_pool, closure)) as pool:
        for i, result in enumerate(pool.map(_run_one, tasks), start=1):
            results.append(result)
            log(f"    run {i}/{len(tasks)}: {result['variant']:<11} seed {result['seed']:>3}"
                f"  best fitness {result['best_fitness']:.3f}"
                f"  chained lap time {result['chained_lap_time']:.3f} s")
    return results


def runs_table(results):
    """One row per run with the scalar results (H.1 and H.2, G.6)."""
    keep = ["variant", "seed", "best_fitness", "own_lap_time", "penalty",
            "support_violation", "closure_violation", "chained_lap_time",
            "chained_support_violation", "chained_closure_violation",
            "overstatement_gap", "lap_closure_gap_kmh", "lap_closure_within_tolerance"]
    table = pd.DataFrame([{k: r[k] for k in keep} for r in results])
    # The overstatement gap is defined for the independent runs; for coupled
    # runs it is zero by construction.
    table.loc[table["variant"] == "coupled", "overstatement_gap"] = np.nan
    return table.sort_values(["variant", "seed"]).reset_index(drop=True)


def convergence_table(results):
    """Median and IQR across seeds of the best fitness in every generation."""
    records = []
    for variant in VARIANTS:
        curves = np.vstack([r["history"] for r in results if r["variant"] == variant])
        for generation in range(curves.shape[1]):
            column = curves[:, generation]
            records.append({"variant": variant, "generation": generation,
                            "median_best_fitness": np.median(column),
                            "q1": np.percentile(column, 25),
                            "q3": np.percentile(column, 75)})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Effect size
# ---------------------------------------------------------------------------
def rank_biserial(differences):
    """
    Matched-pairs rank-biserial correlation (Kerby, 2014): the share of the
    rank sum that favours positive differences minus the share that favours
    negative ones. Zero differences are dropped, as in the Wilcoxon test.
    """
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return np.nan
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def _wilcoxon_p(differences):
    """Two-sided Wilcoxon signed-rank p-value; NaN when every difference is zero."""
    d = np.asarray(differences, dtype=float)
    if np.all(d == 0):
        return np.nan
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


# ---------------------------------------------------------------------------
# H.3  Lap-time comparison
# ---------------------------------------------------------------------------
def lap_time_comparison(runs, epsilon):
    """
    Paired difference per seed: re-scored lap time of the independent run
    minus that of the coupled run (positive = coupled is faster).
    """
    wide = runs.pivot(index="seed", columns="variant", values="chained_lap_time")
    diff = (wide["independent"] - wide["coupled"]).to_numpy()
    p = _wilcoxon_p(diff)
    median = float(np.median(diff))
    gaps = runs.loc[runs["variant"] == "independent", "overstatement_gap"]
    summary = {
        "n_pairs": int(len(diff)),
        "median_chained_lap_time_coupled": float(wide["coupled"].median()),
        "median_chained_lap_time_independent": float(wide["independent"].median()),
        "median_difference_ind_minus_coup_s": median,
        "iqr_difference_s": float(np.percentile(diff, 75) - np.percentile(diff, 25)),
        "wilcoxon_p": p,
        "rank_biserial": rank_biserial(diff),
        "epsilon_rollout_lap_time_mae_s": float(epsilon),
        "significant": bool(p < cfg.ALPHA) if not np.isnan(p) else False,
        # Section III.H.3 (decided by fas, 2026-12-03): the ABSOLUTE value of the
        # median must exceed epsilon, matching the two-sided Wilcoxon test.
        "median_exceeds_epsilon": bool(abs(median) > epsilon),
        "median_overstatement_gap_s": float(gaps.median()),
        "iqr_overstatement_gap_s": float(gaps.quantile(0.75) - gaps.quantile(0.25)),
    }
    summary["meaningful"] = summary["significant"] and summary["median_exceeds_epsilon"]
    paired = wide.reset_index().assign(difference_ind_minus_coup=diff)
    return summary, paired


# ---------------------------------------------------------------------------
# H.4  Target comparison
# ---------------------------------------------------------------------------
def _targets_by_variant(results):
    """Decoded best laps, shape (seeds, 19, K) per variant, in seed order."""
    out = {}
    for variant in VARIANTS:
        chosen = sorted((r for r in results if r["variant"] == variant), key=lambda r: r["seed"])
        out[variant] = np.stack([r["targets"] for r in chosen])
    return out


def target_comparison(results, scaler, fast_ref):
    """
    For each gene (microsector n, KPI k): paired differences coupled minus
    independent across the seeds, two-sided Wilcoxon test, Holm adjustment
    across all 19 x K tests, rank-biserial effect size, and the median
    difference divided by the Fast-lap IQR of that KPI in that microsector.

    Genes that cannot be tested (every difference zero, e.g. a KPI with no
    range in that microsector) get p = 1 and enter the Holm adjustment as
    such (Section III.H.4, decided by fas, 2026-12-03).
    """
    targets = _targets_by_variant(results)
    diff = targets["coupled"] - targets["independent"]          # (seeds, 19, K)
    iqr = fast_ref.kpi_iqr

    records = []
    for n in range(cfg.N_MICROSECTORS):
        for k, kpi in enumerate(scaler.kpis):
            d = diff[:, n, k]
            p = _wilcoxon_p(d)
            median = float(np.median(d))
            records.append({
                "ms": n + 1, "ms_name": cfg.MICROSECTOR_ORDER[n], "kpi": kpi,
                "active_gene": bool(scaler.active[n, k]),
                "median_target_coupled": float(np.median(targets["coupled"][:, n, k])),
                "median_target_independent": float(np.median(targets["independent"][:, n, k])),
                "median_difference_coup_minus_ind": median,
                "fast_iqr": float(iqr[n, k]),
                "median_difference_over_fast_iqr": median / iqr[n, k] if iqr[n, k] > 0 else np.nan,
                "wilcoxon_p": p,
                "rank_biserial": rank_biserial(d),
            })
    table = pd.DataFrame(records)
    p_for_holm = table["wilcoxon_p"].fillna(1.0).to_numpy()
    _, p_adj, _, _ = multipletests(p_for_holm, alpha=cfg.ALPHA, method="holm")
    table["p_holm"] = p_adj
    table["changed"] = table["p_holm"] < cfg.ALPHA

    per_microsector = (table.groupby(["ms", "ms_name"], sort=True)["changed"].sum()
                       .rename("changed_targets").reset_index())
    heat = table.pivot(index="ms", columns="kpi",
                       values="median_difference_over_fast_iqr")[scaler.kpis]
    return table, per_microsector, heat


# ---------------------------------------------------------------------------
# G.7  Coaching targets
# ---------------------------------------------------------------------------
def _instruction(ms, kpi, difference, unit, reference="the fast-lap median"):
    if difference == 0:
        return f"Microsector {ms} ({cfg.MICROSECTOR_ORDER[ms - 1]}): keep {kpi} at {reference}."
    direction = "above" if difference > 0 else "below"
    amount = f"{abs(difference):.3g}{(' ' + unit) if unit else ''}"
    return (f"Microsector {ms} ({cfg.MICROSECTOR_ORDER[ms - 1]}): "
            f"{kpi} {amount} {direction} {reference}.")


def coaching_targets(results, scaler, fast_ref):
    """
    Every run's best lap in original units, as a difference from the median
    of that KPI in that microsector over the Fast-cluster training laps.

    Returns (per-run table, summary table). The summary is, for each variant,
    the best lap of the median run: with the runs ranked by re-scored (chained)
    lap time, the run at the low median, rank (n + 1) // 2 (the 15th of 30)
    (Section III.G.7, decided by fas, 2026-12-03; the median describes the
    typical run of a stochastic optimizer, Ivkovic et al., 2022). A whole
    run is used rather than a per-gene median, because a lap assembled gene by
    gene need not satisfy the constraints of Section III.G.6.
    The targets are judged only by the surrogate model; they are not driven
    in the simulator.
    """
    per_run = []
    for r in results:
        for n in range(cfg.N_MICROSECTORS):
            for k, kpi in enumerate(scaler.kpis):
                target = r["targets"][n, k]
                per_run.append({"variant": r["variant"], "seed": r["seed"], "ms": n + 1,
                                "ms_name": cfg.MICROSECTOR_ORDER[n], "kpi": kpi,
                                "target": target,
                                "fast_median": fast_ref.kpi_median[n, k],
                                "difference_from_fast_median": target - fast_ref.kpi_median[n, k]})
    per_run = pd.DataFrame(per_run)

    median_seed = {}
    for variant in VARIANTS:
        runs = sorted((r for r in results if r["variant"] == variant),
                      key=lambda r: (r["chained_lap_time"], r["seed"]))
        median_seed[variant] = runs[(len(runs) - 1) // 2]["seed"]       # low median
    chosen = per_run[[median_seed[v] == sd for v, sd in zip(per_run["variant"], per_run["seed"])]]
    summary = (chosen.rename(columns={"seed": "median_run_seed", "target": "median_run_target"})
               [["variant", "median_run_seed", "ms", "ms_name", "kpi", "median_run_target",
                 "fast_median"]].reset_index(drop=True))
    summary["difference_from_fast_median"] = summary["median_run_target"] - summary["fast_median"]
    # Spread of each target across all runs of the variant (G.7), so that
    # targets that are consistent across runs can be told from those that vary.
    spread = (per_run.groupby(["variant", "ms", "kpi"])["target"]
              .agg(all_runs_median="median",
                   all_runs_q1=lambda x: np.percentile(x, 25),
                   all_runs_q3=lambda x: np.percentile(x, 75))
              .reset_index())
    summary = summary.merge(spread, on=["variant", "ms", "kpi"], how="left")
    summary["instruction"] = [
        _instruction(row.ms, row.kpi, row.difference_from_fast_median,
                     cfg.KPI_UNITS.get(row.kpi, ""))
        for row in summary.itertuples()]
    return per_run, summary


def best_lap_profiles(results, fast_ref):
    """
    Chained predictions of every best lap per microsector (time and exit
    speed), next to the Fast-cluster training mean entry speed of the
    following microsector, to show where the optimized laps differ from the
    fast laps.
    """
    fast_next_entry = np.append(fast_ref.v_entry_mean[1:], fast_ref.v_entry_mean[0])
    records = []
    for r in results:
        for n in range(cfg.N_MICROSECTORS):
            records.append({"variant": r["variant"], "seed": r["seed"], "ms": n + 1,
                            "ms_name": cfg.MICROSECTOR_ORDER[n],
                            "chained_dt": r["chained_dt"][n],
                            "chained_v_exit": r["chained_v_exit"][n],
                            "fast_mean_speed_at_this_exit": fast_next_entry[n]})
    return pd.DataFrame(records)


def best_genes_table(results, scaler):
    """Scaled genes of every best lap (for reproducing the targets)."""
    records = []
    for r in results:
        for n in range(cfg.N_MICROSECTORS):
            for k, kpi in enumerate(scaler.kpis):
                records.append({"variant": r["variant"], "seed": r["seed"], "ms": n + 1,
                                "kpi": kpi, "gene": r["genes"][n, k]})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# H.6  Plausibility of the best laps, and gain over the initial population
# ---------------------------------------------------------------------------
def plausibility_checks(results, train_rows):
    """
    Compares the chained prediction of every best lap with two limits recorded
    in the training laps of each microsector: the fastest microsector time and
    the highest exit speed. Also reports how far the best fitness improved on
    the best individual of the initial population (generation 0).

    Returns (per-run table, summary per variant).
    """
    fastest_dt = train_rows.groupby("ms")["dt"].min().to_numpy()
    highest_v_exit = train_rows.groupby("ms")["v_exit"].max().to_numpy()
    records = []
    for r in results:
        undercut = np.maximum(0.0, fastest_dt - r["chained_dt"])
        over_speed = np.maximum(0.0, r["chained_v_exit"] - highest_v_exit)
        records.append({"variant": r["variant"], "seed": r["seed"],
                        "microsectors_below_fastest_recorded": int((undercut > 0).sum()),
                        "seconds_below_fastest_recorded": undercut.sum(),
                        "max_exit_speed_above_recorded_kmh": over_speed.max(),
                        "fitness_generation_0": r["history"][0],
                        "fitness_last_generation": r["history"][-1],
                        "fitness_gain": r["history"][0] - r["history"][-1]})
    per_run = pd.DataFrame(records).sort_values(["variant", "seed"]).reset_index(drop=True)
    summary = (per_run.drop(columns="seed").groupby("variant").median()
               .add_prefix("median_").reset_index())
    summary["sum_of_fastest_recorded_microsector_times_s"] = fastest_dt.sum()
    return per_run, summary


# ---------------------------------------------------------------------------
# H.7  Both fitness functions scored on recorded laps
# ---------------------------------------------------------------------------
def scoring_on_recorded_laps(surrogate, scaler, fast_ref, rows, label):
    """
    Scores the recorded KPI values of every lap in `rows` with both fitness
    functions, without the penalty term, and compares the result with the
    recorded lap time. Unlike the re-scoring of optimized laps, this comparison
    is judged by recorded data.

        coupled      : T_coup, chained from the fixed first entry speed (Eq. 3.5, 3.6)
        independent  : T_ind, Fast-cluster mean entry speed in every microsector (Eq. 3.8)

    `rows` should be test laps (not used in training). Returns one row per
    fitness function: MAE, mean error, Spearman rank correlation with the
    recorded lap time, and the paired Wilcoxon test on the absolute errors.
    """
    genes = scaler.encode(to_lap_array(rows, scaler.kpis))
    recorded = to_lap_array(rows, ["dt"])[:, :, 0].sum(axis=1)
    predicted = {"coupled": CoupledFitness(surrogate, scaler, fast_ref).lap_time(genes)[0],
                 "independent": IndependentFitness(surrogate, scaler, fast_ref).lap_time(genes)[0]}
    abs_error = {name: np.abs(t - recorded) for name, t in predicted.items()}
    p_value = _wilcoxon_p(abs_error["independent"] - abs_error["coupled"])
    coupled_closer = int((abs_error["coupled"] < abs_error["independent"]).sum())
    records = []
    for name, t in predicted.items():
        records.append({"laps_scored": label, "n_laps": len(recorded), "fitness_function": name,
                        "lap_time_mae_s": abs_error[name].mean(),
                        "lap_time_mean_error_s": (t - recorded).mean(),
                        "spearman_with_recorded": spearmanr(t, recorded)[0],
                        "wilcoxon_p_abs_error": p_value,
                        "laps_where_coupled_is_closer": coupled_closer})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# H.5  Uncertainty band from the cross-validation fold models
# ---------------------------------------------------------------------------
def fold_models(train_rows, kpis, params):
    """Surrogate models fitted on the training part of each driver-grouped fold."""
    from sklearn.model_selection import GroupKFold
    from step4_surrogate import SurrogateModel
    groups = train_rows["driver"].to_numpy()
    models = []
    for train_idx, _ in GroupKFold(n_splits=cfg.CV_FOLDS).split(train_rows, groups=groups):
        models.append(SurrogateModel(kpis, params).fit(train_rows.iloc[train_idx]))
    return models


def fold_uncertainty(results, models, fast_ref, epsilon):
    """
    Re-scores (chained) every best lap with every fold model.

    Returns (per-run table, per-seed table, summary):
      per run  : median, min, max and SD of the fold lap times
      per seed : in how many fold models the coupled lap is faster than the
                 independent lap of the same seed, and the fold median difference
      per model: the H.3 test with that fold model as the judge
      summary  : per variant, median band width; share of seeds where the
                 coupled lap is faster in all fold models; whether the H.3
                 verdict is meaningful under every fold model
    """
    from step4_surrogate import rollout
    per_run = []
    fold_times = {}
    for r in results:
        values = r["targets"][None, :, :]
        times = np.array([rollout(m, values, fast_ref.v_entry_1)[2][0] for m in models])
        fold_times[(r["variant"], r["seed"])] = times
        per_run.append({"variant": r["variant"], "seed": r["seed"],
                        "chained_lap_time": r["chained_lap_time"],
                        "fold_median": np.median(times), "fold_min": times.min(),
                        "fold_max": times.max(), "fold_sd": times.std(ddof=1),
                        "fold_band_width": times.max() - times.min()})
    per_run = pd.DataFrame(per_run).sort_values(["variant", "seed"]).reset_index(drop=True)
    per_seed = []
    for seed in sorted({r["seed"] for r in results}):
        diff = fold_times[("independent", seed)] - fold_times[("coupled", seed)]
        per_seed.append({"seed": seed, "folds_coupled_faster": int((diff > 0).sum()),
                         "folds": len(diff), "fold_median_difference_s": np.median(diff),
                         "fold_min_difference_s": diff.min()})
    per_seed = pd.DataFrame(per_seed)

    # Section III.H.5 (decided by fas, 2026-12-03): the H.3 rule is repeated
    # with each fold model as the judge. A difference is robust only if it is
    # meaningful (significant AND |median| > epsilon) under every fold model.
    seeds = sorted({r["seed"] for r in results})
    per_model = []
    for m in range(len(models)):
        diff = np.array([fold_times[("independent", s)][m] - fold_times[("coupled", s)][m]
                         for s in seeds])
        p = _wilcoxon_p(diff)
        median = float(np.median(diff))
        significant = bool(p < cfg.ALPHA) if not np.isnan(p) else False
        per_model.append({"fold_model": m + 1, "median_difference_ind_minus_coup_s": median,
                          "wilcoxon_p": p, "rank_biserial": rank_biserial(diff),
                          "significant": significant,
                          "median_exceeds_epsilon": bool(abs(median) > epsilon),
                          "meaningful": significant and abs(median) > epsilon})
    per_model = pd.DataFrame(per_model)
    summary = {"meaningful_in_all_fold_models": bool(per_model["meaningful"].all()),
               "fold_models_meaningful": int(per_model["meaningful"].sum()),
               "median_band_width_s": per_run.groupby("variant")["fold_band_width"].median().to_dict(),
               "median_fold_sd_s": per_run.groupby("variant")["fold_sd"].median().to_dict(),
               "seeds_coupled_faster_in_all_folds": int((per_seed["folds_coupled_faster"]
                                                         == per_seed["folds"]).sum()),
               "seeds": len(per_seed),
               "median_fold_difference_s": float(per_seed["fold_median_difference_s"].median()),
               "epsilon_s": epsilon}
    return per_run, per_seed, per_model, summary
