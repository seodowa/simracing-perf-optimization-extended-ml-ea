"""
Runs the whole Chapter III pipeline, step by step.

    python main.py --data "segment level data behaviour.csv"
    python main.py --data "segment level data behaviour.csv" --external external_laps.csv
    python main.py --data "segment level data behaviour.csv" --quick      (fast smoke test)

Steps (one module each):
    1  step1_preprocessing.py     Section III.C  lap filter, driver split, KPIs, CV table
    2  step2_stratification.py    Section III.D  K-Means on lap time, Fast reference
    3  step3_feature_selection.py Section III.E  Pearson filter, TreeSHAP, top K KPIs
    4  step4_surrogate.py         Section III.F  XGBoost surrogate model, tuning, test, rollout
    5  step5_ga_fitness.py        Section III.G  GA (DEAP), coupled and independent fitness
    6  step6_comparison.py        Section III.H  60 runs, re-scoring, Wilcoxon, Holm, targets

All results are written to the --out folder (CSV, JSON and PNG).
"""

import argparse
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import pandas as pd

import config as cfg
import plots
import step1_preprocessing as s1
import step2_stratification as s2
import step3_feature_selection as s3
import step4_surrogate as s4
import step5_ga_fitness as s5
import step6_comparison as s6


class Logger:
    """Prints to the screen and to run_log.txt in the output folder."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.started = time.time()

    def __call__(self, message=""):
        line = f"[{time.time() - self.started:7.0f} s] {message}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Chapter III pipeline")
    parser.add_argument("--data", default="segment level data behaviour.csv",
                        help="segment-level CSV of the main dataset (Hojaji et al., 2024b)")
    parser.add_argument("--external", default=None,
                        help="optional: segment-level CSV of the external test set, exported "
                             "with the same MoTeC workspace (same columns as --data)")
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument("--seeds", type=int, default=cfg.N_SEEDS, help="number of paired seeds")
    parser.add_argument("--generations", type=int, default=cfg.GA_GENERATIONS)
    parser.add_argument("--jobs", type=int, default=cfg.N_JOBS,
                        help="parallel processes for the GA runs (-1 = all cores)")
    parser.add_argument("--params", default=None,
                        help="optional: JSON file with surrogate hyperparameters; skips the "
                             "grid search (e.g. best_params.json from an earlier run)")
    parser.add_argument("--k", default=None,
                        help="rule for the number of clusters: 'combined', 'elbow', 'silhouette' or an "
                             "integer (default: K_SELECTION in config.py)")
    parser.add_argument("--as-written", action="store_true",
                        help="run Chapter III as first written: time target in seconds, "
                             "no support guard, uniform random initial population")
    parser.add_argument("--support-percentile", type=float, default=None,
                        help="tolerance of the support guard as a percentile of the training "
                             "nearest-neighbour distances (default: SUPPORT_PERCENTILE in "
                             "config.py); used for the sensitivity runs")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: one grid setting, 3 seeds, 20 generations")
    return parser.parse_args()


def save(table, out, name):
    table.to_csv(os.path.join(out, name), index=False)


def main():
    args = parse_args()
    if args.k is not None:
        cfg.K_SELECTION = int(args.k) if args.k.isdigit() else args.k
    if args.as_written:
        cfg.SURROGATE_TIME_TARGET = "absolute"
        cfg.SUPPORT_GUARD = False
        cfg.GA_INITIALIZATION = "random"
    if args.support_percentile is not None:
        cfg.SUPPORT_PERCENTILE = args.support_percentile
    if args.quick:
        cfg.PARAM_GRID = {"max_depth": [5], "learning_rate": [0.1], "n_estimators": [200],
                          "subsample": [1.0], "min_child_weight": [1]}
        args.seeds, args.generations = min(args.seeds, 3), min(args.generations, 20)

    os.makedirs(args.out, exist_ok=True)
    log = Logger(os.path.join(args.out, "run_log.txt"))
    summary = {"python": platform.python_version(), "machine": platform.platform(),
               "processor": platform.processor(), "cpu_count": os.cpu_count(),
               "quick_mode": args.quick}

    # ------------------------------------------------------------------ Step 1
    log("Step 1  Data preprocessing (III.C)")
    rows = s1.load_segment_table(args.data)
    rows, filter_report = s1.filter_laps(rows)
    log(f"    laps {filter_report['laps_before']} -> {filter_report['laps_after']}, "
        f"drivers {filter_report['drivers_before']} -> {filter_report['drivers_after']} "
        f"(|z| > 3 removed {filter_report['removed_z_outliers']})")
    rows = s1.split_by_driver(rows)
    train = rows[rows["subset"] == "train"].reset_index(drop=True)
    test = rows[rows["subset"] == "test"].reset_index(drop=True)
    split = {subset: {"drivers": int(part["driver"].nunique()),
                      "laps": int(part["lap_id"].nunique()), "rows": int(len(part))}
             for subset, part in (("train", train), ("test", test))}
    log(f"    split by driver: train {split['train']}, test {split['test']}")
    summary.update(filter=filter_report, split=split)
    save(rows.drop_duplicates("lap_id")[["lap_id", "driver", "lap", "lap_time", "subset"]],
         args.out, "step1_laps_and_split.csv")

    consistency = s1.kpi_consistency(rows, cfg.CANDIDATE_KPIS)

    # ------------------------------------------------------------------ Step 2
    log("Step 2  Performance stratification (III.D)")
    lap_times = rows.drop_duplicates("lap_id")["lap_time"]
    if isinstance(cfg.K_SELECTION, int):
        # k fixed (k = 3, Hojaji et al., 2026, Sec. 3.3); no Elbow/Silhouette check.
        k_table, k = None, cfg.K_SELECTION
    else:
        k_table, k = s2.choose_k(lap_times)
    rows, tiers = s2.cluster_laps(rows, k)
    train = rows[rows["subset"] == "train"].reset_index(drop=True)
    test = rows[rows["subset"] == "test"].reset_index(drop=True)
    log(f"    k = {k} ({cfg.K_SELECTION}); Fast cluster: "
        f"{int(tiers.loc[0, 'laps'])} laps, up to {tiers.loc[0, 'lap_time_max']:.3f} s")
    if k_table is not None:
        save(k_table, args.out, "step2_k_selection.csv")
        plots.k_selection(k_table, os.path.join(args.out, "fig_step2_k_selection.png"))
    save(tiers, args.out, "step2_tiers.csv")
    summary["clusters"] = {"k": k, "rule": str(cfg.K_SELECTION),
                           "tiers": tiers.to_dict(orient="records")}

    # ------------------------------------------------------------------ Step 3
    log("Step 3  Feature selection (III.E), training laps only")
    selection = s3.run(train)
    kpis = selection["selected_kpis"]
    log(f"    passed Pearson filter: {int(selection['pearson_table']['passes'].sum())} "
        f"of {len(cfg.CANDIDATE_KPIS)}; selected K = {len(kpis)}: {', '.join(kpis)}")
    save(selection["pearson_table"], args.out, "step3_pearson_filter.csv")
    save(selection["ranking"], args.out, "step3_kpi_ranking.csv")
    save(selection["per_microsector_selected"], args.out, "step3_importance_per_microsector.csv")
    save(selection["per_microsector_all"], args.out, "step3_importance_per_microsector_all.csv")
    plots.importance_heatmap(selection["per_microsector_selected"],
                             os.path.join(args.out, "fig_step3_importance.png"))
    consistency["selected"] = consistency["kpi"].isin(kpis)
    save(consistency, args.out, "step1_kpi_consistency_cv.csv")
    summary["selected_kpis"] = kpis

    # ------------------------------------------------------------------ Step 4
    log("Step 4  Surrogate model (III.F)")
    if args.params:
        with open(args.params, encoding="utf-8") as fh:
            best = json.load(fh)
        log(f"    hyperparameters from {args.params}: {best}")
    else:
        n_settings = int(np.prod([len(v) for v in cfg.PARAM_GRID.values()]))
        log(f"    grid search: {n_settings} settings x {cfg.CV_FOLDS} folds grouped by driver")
        cv_table, best = s4.tune(train, kpis, log=log)
        save(cv_table, args.out, "step4_cv_grid.csv")
        log(f"    best setting: {best}")
    with open(os.path.join(args.out, "best_params.json"), "w", encoding="utf-8") as fh:
        json.dump(best, fh, indent=2)

    surrogate = s4.SurrogateModel(kpis, best).fit(train)
    surrogate.save(os.path.join(args.out, "surrogate_model.json"))

    test_summary, test_per_ms = s4.evaluate_rows(surrogate, test, "test")
    roll, roll_boundary, roll_laps = s4.evaluate_rollout(surrogate, test, "test")
    fast_test = test[test["is_fast"]]
    if not fast_test.empty:
        roll_fast, _, _ = s4.evaluate_rollout(surrogate, fast_test, "test (Fast cluster)")
    else:
        roll_fast = None
    epsilon = roll["lap_time_mae"]
    for record in test_summary.to_dict(orient="records"):
        log(f"    test, {record['laps']} laps: MAE dt {record['mae_dt']:.3f} s "
            f"(R2 {record['r2_dt']:.3f}), MAE v_exit {record['mae_v_exit']:.2f} km/h "
            f"(R2 {record['r2_v_exit']:.3f})")
    log(f"    lap rollout on test laps: lap-time MAE = epsilon = {epsilon:.3f} s, "
        f"R2 {roll['lap_time_r2']:.3f}")
    save(test_summary, args.out, "step4_test_metrics.csv")
    save(test_per_ms, args.out, "step4_test_metrics_per_microsector.csv")
    save(pd.DataFrame([r for r in (roll, roll_fast) if r]), args.out, "step4_rollout_summary.csv")
    save(roll_boundary, args.out, "step4_rollout_boundary_speed.csv")
    save(roll_laps, args.out, "step4_rollout_per_lap.csv")
    summary["surrogate"] = {"params": best, "test": test_summary.to_dict(orient="records"),
                            "rollout": roll, "rollout_fast": roll_fast, "epsilon_s": epsilon}

    if args.external:
        log("Step 4  External test set (III.F.5)")
        external = s1.load_segment_table(args.external)
        external, ext_filter = s1.filter_laps(external)
        ext = s4.evaluate_external(surrogate, train, external)
        for name, table in ext.items():
            save(table, args.out, f"step4_external_{name}.csv")
        log(f"    external: {ext_filter['laps_after']} laps from {ext_filter['drivers_after']} "
            f"drivers; rollout lap-time MAE {ext['rollout'].loc[0, 'lap_time_mae']:.3f} s; "
            f"out-of-range share {ext['rollout'].loc[0, 'out_of_range_share']:.3f}")
        summary["external"] = {"filter": ext_filter,
                               "rows": ext["rows"].to_dict(orient="records"),
                               "rollout": ext["rollout"].to_dict(orient="records")}
    else:
        log("    external test set not given (--external); skipped")

    # ------------------------------------------------------------------ Step 5
    log("Step 5  Encoding, Fast reference and fitness functions (III.G)")
    scaler = s1.GeneScaler.fit(train, kpis)
    fast_ref = s2.fast_reference(rows, kpis, scaler)
    save(scaler.to_table(), args.out, "step5_gene_scaling.csv")
    fast_table = pd.DataFrame({"ms": np.arange(1, cfg.N_MICROSECTORS + 1),
                               "ms_name": cfg.MICROSECTOR_ORDER,
                               "fast_mean_entry_speed_kmh": fast_ref.v_entry_mean})
    for k_index, kpi in enumerate(kpis):
        fast_table[f"{kpi}_median"] = fast_ref.kpi_median[:, k_index]
        fast_table[f"{kpi}_iqr"] = fast_ref.kpi_iqr[:, k_index]
    save(fast_table, args.out, "step5_fast_reference.csv")
    log(f"    {scaler.n_genes} genes ({int(scaler.active.sum())} with a training range); "
        f"Fast reference from {fast_ref.n_laps} training laps; "
        f"fixed v_entry,1 = {fast_ref.v_entry_1:.2f} km/h")

    guard = s5.SupportGuard(train, scaler) if cfg.SUPPORT_GUARD else None
    if guard is not None:
        save(pd.DataFrame({"ms": np.arange(1, cfg.N_MICROSECTORS + 1),
                           "ms_name": cfg.MICROSECTOR_ORDER,
                           "tolerance": guard.tolerance}), args.out, "step5_support_tolerance.csv")
    closure = None
    if guard is not None and cfg.LAP_CLOSURE_CONSTRAINT:
        closure = s5.LapClosure(train[train["is_fast"]], fast_ref.v_entry_1)
        closure.set_span(guard.v_span[0])
        log(f"    lap closure: tau_c = {closure.tolerance:.2f} km/h "
            f"({closure.percentile}th percentile of |gap| over Fast training laps; "
            f"median recorded gap {np.median(closure.recorded_gap):.2f} km/h)")
        summary["lap_closure"] = {"tolerance_kmh": closure.tolerance,
                                  "percentile": closure.percentile,
                                  "recorded_gap_median_kmh": float(np.median(closure.recorded_gap)),
                                  "recorded_abs_gap_median_kmh": float(np.median(np.abs(closure.recorded_gap)))}
    # Everything the prototype (coach.py, Section III.G.8) needs, so that it
    # uses the trained model and tolerances without refitting them.
    with open(os.path.join(args.out, "prototype_bundle.pkl"), "wb") as fh:
        pickle.dump({"surrogate": surrogate, "scaler": scaler, "fast_ref": fast_ref,
                     "guard": guard, "closure": closure, "kpis": kpis,
                     "epsilon_s": epsilon,
                     "test_mae_dt_per_ms": test_per_ms["mae_dt"].to_numpy(),
                     "train_ranges": train[["ms"] + kpis + ["v_entry"]].copy(),
                     "generations": args.generations}, fh)
    log("    saved prototype_bundle.pkl for coach.py (III.G.8)")

    initial_pool = (scaler.encode(s1.to_lap_array(train, kpis))
                    if cfg.GA_INITIALIZATION == "recorded_laps" else None)
    log(f"    time target: {surrogate.time_target}; support guard: "
        f"{'off' if guard is None else guard.mode}"
        f"{' (KPIs + entry speed)' if guard is not None and guard.include_entry_speed else ''}; "
        f"initial population: {cfg.GA_INITIALIZATION}")
    summary["ga"] = {"genes": scaler.n_genes, "active_genes": int(scaler.active.sum()),
                     "fast_training_laps": fast_ref.n_laps, "v_entry_1": fast_ref.v_entry_1,
                     "seeds": args.seeds, "generations": args.generations,
                     "time_target": surrogate.time_target, "support_guard": cfg.SUPPORT_GUARD,
                     "support_include_entry_speed": cfg.SUPPORT_INCLUDE_ENTRY_SPEED,
                     "support_mode": cfg.SUPPORT_MODE, "support_weight": cfg.SUPPORT_WEIGHT,
                     "support_percentile": cfg.SUPPORT_PERCENTILE,
                     "initialization": cfg.GA_INITIALIZATION}

    # ------------------------------------------------------------------ Step 6
    log(f"Step 6  {args.seeds} seeds x 2 fitness functions (III.H)")
    results = s6.run_all(surrogate, scaler, fast_ref, n_seeds=args.seeds,
                         generations=args.generations, n_jobs=args.jobs, log=log,
                         guard=guard, initial_pool=initial_pool, closure=closure)
    runs = s6.runs_table(results)
    save(runs, args.out, "step6_runs.csv")
    conv = s6.convergence_table(results)
    save(conv, args.out, "step6_convergence.csv")
    plots.convergence(conv, os.path.join(args.out, "fig_step6_convergence.png"))
    save(s6.best_genes_table(results, scaler), args.out, "step6_best_genes_scaled.csv")
    save(s6.best_lap_profiles(results, fast_ref), args.out, "step6_best_lap_profiles.csv")

    lap_summary, paired = s6.lap_time_comparison(runs, epsilon)
    save(paired, args.out, "step6_lap_time_pairs.csv")
    log(f"    median re-scored lap time: coupled {lap_summary['median_chained_lap_time_coupled']:.3f} s, "
        f"independent {lap_summary['median_chained_lap_time_independent']:.3f} s")
    log(f"    median difference {lap_summary['median_difference_ind_minus_coup_s']:.3f} s, "
        f"Wilcoxon p = {lap_summary['wilcoxon_p']:.3g}, rank-biserial "
        f"{lap_summary['rank_biserial']:.3f}, epsilon {epsilon:.3f} s -> "
        f"meaningful: {lap_summary['meaningful']}")
    log(f"    median overstatement gap (independent) {lap_summary['median_overstatement_gap_s']:.3f} s")

    targets_table, changed_per_ms, heat = s6.target_comparison(results, scaler, fast_ref)
    save(targets_table, args.out, "step6_target_comparison.csv")
    save(changed_per_ms, args.out, "step6_changed_targets_per_microsector.csv")
    changed_matrix = (targets_table.pivot(index="ms", columns="kpi", values="changed")[kpis]
                      .to_numpy(dtype=bool))
    plots.target_heatmap(heat, changed_matrix, os.path.join(args.out, "fig_step6_target_heatmap.png"))
    log(f"    targets changed after Holm: {int(targets_table['changed'].sum())} "
        f"of {len(targets_table)}")

    per_run_targets, coaching = s6.coaching_targets(results, scaler, fast_ref)
    save(per_run_targets, args.out, "step6_targets_per_run.csv")
    save(coaching, args.out, "step6_coaching_targets.csv")

    # H.6 plausibility checks and H.7 scoring of recorded laps
    checks_per_run, checks = s6.plausibility_checks(results, train)
    save(checks_per_run, args.out, "step6_plausibility_per_run.csv")
    save(checks, args.out, "step6_plausibility_summary.csv")
    for row in checks.itertuples():
        log(f"    {row.variant:<11s} best laps: {row.median_seconds_below_fastest_recorded:.3f} s below "
            f"the fastest recorded microsector times, exit speed up to "
            f"{row.median_max_exit_speed_above_recorded_kmh:.1f} km/h above the recorded maximum, "
            f"fitness gain over the initial population {row.median_fitness_gain:.3f} (medians)")
    scoring = [s6.scoring_on_recorded_laps(surrogate, scaler, fast_ref, test, "test, all laps")]
    if not fast_test.empty:
        scoring.insert(0, s6.scoring_on_recorded_laps(surrogate, scaler, fast_ref, fast_test,
                                                      "test, Fast cluster"))
    scoring = pd.concat(scoring, ignore_index=True)
    save(scoring, args.out, "step6_scoring_on_recorded_laps.csv")
    for row in scoring[scoring["laps_scored"] == "test, Fast cluster"].itertuples():
        log(f"    recorded Fast-cluster test laps scored by the {row.fitness_function} fitness: "
            f"MAE {row.lap_time_mae_s:.3f} s, Spearman {row.spearman_with_recorded:.3f}")

    if cfg.FOLD_UNCERTAINTY:
        log(f"    uncertainty band: re-scoring best laps with {cfg.CV_FOLDS} fold models")
        models = s6.fold_models(train, kpis, best)
        unc_runs, unc_seeds, unc_models, unc = s6.fold_uncertainty(results, models, fast_ref, epsilon)
        save(unc_runs, args.out, "step6_uncertainty_per_run.csv")
        save(unc_seeds, args.out, "step6_uncertainty_per_seed.csv")
        save(unc_models, args.out, "step6_uncertainty_per_fold_model.csv")
        lap_summary["meaningful_in_all_fold_models"] = unc["meaningful_in_all_fold_models"]
        lap_summary["robust"] = lap_summary["meaningful"] and unc["meaningful_in_all_fold_models"]
        log(f"    H.3 rule per fold model: meaningful in {unc['fold_models_meaningful']}/"
            f"{len(unc_models)} models -> robust: {lap_summary['robust']}")
        log(f"    fold band width (median): {unc['median_band_width_s']}; coupled faster in all "
            f"folds for {unc['seeds_coupled_faster_in_all_folds']}/{unc['seeds']} seeds; "
            f"median fold difference {unc['median_fold_difference_s']:.3f} s")
        summary["uncertainty"] = unc

    summary["comparison"] = lap_summary
    summary["targets_changed"] = int(targets_table["changed"].sum())
    if "lap_closure_within_tolerance" in runs:
        summary["lap_closure_within_tolerance"] = runs.groupby("variant")["lap_closure_within_tolerance"].sum().to_dict()
    summary["lap_closure_gap_kmh_median"] = runs.groupby("variant")["lap_closure_gap_kmh"].median().to_dict()
    summary["plausibility_checks"] = checks.to_dict(orient="records")
    summary["scoring_on_recorded_laps"] = scoring.to_dict(orient="records")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"Done. Results in {os.path.abspath(args.out)}")
    log.close()


if __name__ == "__main__":
    sys.exit(main())
