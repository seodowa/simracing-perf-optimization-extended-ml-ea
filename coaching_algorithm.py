"""
Prototype (Chapter III, Section G.8): coaching from one driver's own laps.

Copy of coach.py for the UI (app.py). The GA loop of step5.run_ga is copied
here so that every run prints its best fitness after each generation, as
"GEN <seed> <generation> <best fitness>"; the GA itself is unchanged, so the
results are the same as those of coach.py.

    python coaching_algorithm.py --driver my_laps.csv
    python coaching_algorithm.py --driver my_laps.csv --model results/prototype_bundle.pkl --out coach_report
    python coaching_algorithm.py --driver D_071_test_laps.csv          (example: a held-out test driver)

Input: the driver's laps as a segment-level CSV, exported and processed the
same way as the external test set (Section B.2; same columns as the main
dataset). The trained model and tolerances are read from the bundle that
main.py saves (prototype_bundle.pkl); nothing is refitted.

Steps:
  1  Lap filter of Section C.2.
  2  Applicability check: share of the driver's rows with any input outside
     its training range (Section F.5), shown as a warning only (fas,
     2026-12-03: no sourced threshold for withholding advice).
  3  GA of Section G.1 with the coupled fitness (G.3), penalty term (G.4) and
     feasibility constraints (G.6), unchanged, with the 30 seeds of H.1 and
     v_entry,1 = Fast-cluster mean (fas, 2026-12-03). The initial population
     is drawn from the TRAINING laps, as in G.2 (fas, 2026-12-03). A start
     from the driver's own laps (--start driver) was tested on held-out test
     driver D_071: 0 of 30 runs satisfied the constraints within 200
     generations, because a new driver's laps lie outside the support region
     (2 of 238 test laps satisfy S + C = 0). The optimized lap therefore does
     not depend on the driver; the advice is personal through the comparison
     with the driver's own reference lap (step 5).
  4  Optimized lap = best lap of the low-median run by chained lap time, as in
     G.7 (Ivkovic et al., 2022); spread of each target across runs reported.
  5  Reference lap = the driver's low-median lap by recorded lap time (sum of
     recorded microsector times, as in F.4), chained from the same v_entry,1.
  6  Report: microsectors ranked by predicted chained time gain (reference
     minus optimized); a gain smaller than that microsector's test MAE of dt
     (F.3) is flagged; the total gain is compared with epsilon (F.4).

The advice is judged by the surrogate model only; it has not been tested by
driving it in ACC (G.7).

Outputs (in --out):
  coach_report.txt          the report for the driver
  coach_microsectors.csv    per microsector: times, exit speeds, gain, flag
  coach_targets.csv         per microsector and KPI: optimized value, the
                            driver's value, difference, spread across runs,
                            instruction
  coach_runs.csv            every GA run (seed, chained lap time, S, C)
  coach_summary.json        the numbers of the report
"""

import argparse
import json
import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools

import config as cfg
import step1_preprocessing as s1
import step4_surrogate as s4
import step6_comparison as s6
from step5_ga_fitness import CoupledFitness, _clip_and_mask, _evaluate_batch


def parse_args():
    parser = argparse.ArgumentParser(description="Coaching prototype (Section III.G.8)")
    parser.add_argument("--driver", required=True,
                        help="segment-level CSV of the driver's laps (same columns as the main dataset)")
    parser.add_argument("--driver-id", default=None,
                        help="which driver to coach, if the CSV holds more than one")
    parser.add_argument("--model", default=os.path.join("results", "prototype_bundle.pkl"),
                        help="bundle saved by main.py")
    parser.add_argument("--out", default="coach_report", help="output folder")
    parser.add_argument("--seeds", type=int, default=cfg.N_SEEDS)
    parser.add_argument("--generations", type=int, default=None,
                        help="default: the number used by main.py for the bundle")
    parser.add_argument("--jobs", type=int, default=cfg.N_JOBS)
    parser.add_argument("--start", choices=("training", "driver"), default="training",
                        help="initial population: the training laps (G.2, G.8; default) or "
                             "the driver's own laps (tested, not used: see step 3 above)")
    return parser.parse_args()


def run_ga(fitness_function, scaler, seed, generations, initial_pool,
           population_size=cfg.GA_POPULATION):
    random.seed(seed)
    np.random.seed(seed)

    shape = scaler.minimum.shape
    active_mask = scaler.active.ravel().tolist()

    toolbox = base.Toolbox()
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0.0,
                     sigma=cfg.GA_MUTATION_SIGMA, indpb=cfg.GA_MUTATION_GENE_PROB)
    toolbox.register("select", tools.selTournament, tournsize=cfg.GA_TOURNAMENT_SIZE)

    population = [creator.Individual(
        initial_pool[random.randrange(len(initial_pool))].ravel().tolist())
        for _ in range(population_size)]
    for individual in population:
        _clip_and_mask(individual, active_mask)
    _evaluate_batch(population, fitness_function, shape)
    # One write per line: with `python -u`, print() writes text and "\n" separately,
    # so lines from parallel workers interleave and break coach_page.py's parser.
    sys.stdout.write(f"GEN {seed} 0 {min(ind.fitness.values[0] for ind in population)}\n")

    for generation in range(1, generations + 1):
        elites = [toolbox.clone(ind) for ind in tools.selBest(population, cfg.GA_ELITES)]
        parents = toolbox.select(population, population_size - cfg.GA_ELITES)
        offspring = algorithms.varAnd(parents, toolbox, cxpb=cfg.GA_CROSSOVER_PROB,
                                      mutpb=cfg.GA_MUTATION_INDIVIDUAL_PROB)
        for individual in offspring:
            if not individual.fitness.valid:
                _clip_and_mask(individual, active_mask)
        _evaluate_batch([ind for ind in offspring if not ind.fitness.valid],
                        fitness_function, shape)
        population = elites + offspring
        sys.stdout.write(
            f"GEN {seed} {generation} {min(ind.fitness.values[0] for ind in population)}\n")

    return np.asarray(tools.selBest(population, 1)[0], dtype=float).reshape(shape)


_WORKER = {}


def _init_worker(surrogate, scaler, fast_ref, guard, closure, generations, initial_pool):
    surrogate.set_threads(1)
    _WORKER.update(coupled=CoupledFitness(surrogate, scaler, fast_ref, guard, closure=closure),
                   scaler=scaler, generations=generations, initial_pool=initial_pool)


def _run_one(seed):
    coupled, scaler = _WORKER["coupled"], _WORKER["scaler"]
    genes = run_ga(coupled, scaler, seed, _WORKER["generations"], _WORKER["initial_pool"])
    _, _, _, support, closure_violation = coupled(genes[None])
    chained_time, chained_dt, v_exit = coupled.lap_time(genes[None])
    return {"seed": seed, "chained_lap_time": float(chained_time[0]),
            "chained_dt": chained_dt[0], "chained_v_exit": v_exit[0],
            "support_violation": float(support[0]),
            "closure_violation": float(closure_violation[0]),
            "lap_closure_gap_kmh": float(v_exit[0, -1] - coupled.fast_ref.v_entry_1),
            "targets": scaler.decode(genes)}


def run_all(surrogate, scaler, fast_ref, guard, closure, n_seeds, generations, n_jobs,
            initial_pool):
    seeds = list(range(cfg.FIRST_SEED, cfg.FIRST_SEED + n_seeds))
    workers = os.cpu_count() if n_jobs in (-1, None) else max(1, n_jobs)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(surrogate, scaler, fast_ref, guard, closure,
                                       generations, initial_pool)) as pool:
        return list(pool.map(_run_one, seeds))


def low_median_index(values, tie_breaker):
    """Index of the low median: rank (n + 1) // 2 after sorting by (value, tie_breaker)."""
    order = sorted(range(len(values)), key=lambda i: (values[i], tie_breaker[i]))
    return order[(len(order) - 1) // 2]


def main():
    args = parse_args()
    with open(args.model, "rb") as fh:
        bundle = pickle.load(fh)
    surrogate, scaler, fast_ref = bundle["surrogate"], bundle["scaler"], bundle["fast_ref"]
    guard, closure, kpis = bundle["guard"], bundle["closure"], bundle["kpis"]
    epsilon, ms_mae = bundle["epsilon_s"], np.asarray(bundle["test_mae_dt_per_ms"])
    generations = args.generations or bundle["generations"]
    os.makedirs(args.out, exist_ok=True)

    # ---------------------------------------------------------------- 1 input
    rows = s1.load_segment_table(args.driver)
    if args.driver_id is not None:
        rows = rows[rows["driver"].astype(str) == str(args.driver_id)].reset_index(drop=True)
    drivers = rows["driver"].unique()
    if len(drivers) != 1:
        raise SystemExit(f"The CSV holds {len(drivers)} drivers; choose one with --driver-id.")
    rows, filter_report = s1.filter_laps(rows)
    if rows.empty:
        raise SystemExit("No laps left after the lap filter (Section C.2).")
    driver = str(drivers[0])
    print(f"Driver {driver}: {filter_report['laps_after']} of {filter_report['laps_before']} "
          f"laps kept by the lap filter (C.2)")

    # ------------------------------------------------------- 2 applicability
    out_share = s4.out_of_range_share(surrogate, bundle["train_ranges"], rows)

    # ------------------------------------------------------------- 3 search
    driver_values = s1.to_lap_array(rows, kpis)                    # (laps, 19, K)
    if args.start == "training":
        initial_pool = scaler.encode(s1.to_lap_array(bundle["train_ranges"], kpis))
    else:
        initial_pool = scaler.encode(driver_values)                # clipped to [0, 1] by the GA
    print(f"GA: {args.seeds} seeds x {generations} generations, coupled fitness, "
          f"start from {len(initial_pool)} {args.start} laps")
    results = run_all(surrogate, scaler, fast_ref, guard, closure, args.seeds, generations,
                      args.jobs, initial_pool)

    # ------------------------------------------------- 4 optimized lap (G.7)
    best = results[low_median_index([r["chained_lap_time"] for r in results],
                                    [r["seed"] for r in results])]
    all_targets = np.stack([r["targets"] for r in results])        # (runs, 19, K)

    # ------------------------------------------------------- 5 reference lap
    recorded = rows.groupby("lap_id", sort=False)["dt"].sum()      # sum of recorded dt (F.4)
    ids = s1.lap_ids(rows)
    ref_i = low_median_index([recorded[i] for i in ids], list(range(len(ids))))
    ref_values = driver_values[ref_i]                              # (19, K)
    coupled = CoupledFitness(surrogate, scaler, fast_ref, guard, closure=closure)
    ref_total, ref_dt, ref_v_exit = coupled.lap_time(scaler.encode(ref_values)[None])
    ref_dt, ref_v_exit, ref_total = ref_dt[0], ref_v_exit[0], float(ref_total[0])

    # -------------------------------------------------------------- 6 report
    gain = ref_dt - best["chained_dt"]
    micro = pd.DataFrame({
        "ms": np.arange(1, cfg.N_MICROSECTORS + 1),
        "ms_name": cfg.MICROSECTOR_ORDER,
        "reference_chained_dt": ref_dt,
        "optimized_chained_dt": best["chained_dt"],
        "predicted_gain_s": gain,
        "test_mae_dt_s": ms_mae,
        "gain_within_model_error": np.abs(gain) < ms_mae,
        "reference_chained_v_exit": ref_v_exit,
        "optimized_chained_v_exit": best["chained_v_exit"],
        "driver_recorded_dt": rows[rows["lap_id"] == ids[ref_i]]["dt"].to_numpy(),
    }).sort_values("predicted_gain_s", ascending=False).reset_index(drop=True)

    records = []
    for n in range(cfg.N_MICROSECTORS):
        for k, kpi in enumerate(kpis):
            difference = best["targets"][n, k] - ref_values[n, k]
            iqr = fast_ref.kpi_iqr[n, k]
            records.append({
                "ms": n + 1, "ms_name": cfg.MICROSECTOR_ORDER[n], "kpi": kpi,
                "unit": cfg.KPI_UNITS.get(kpi, ""),
                "optimized": best["targets"][n, k],
                "your_reference_lap": ref_values[n, k],
                "difference": difference,
                "difference_over_fast_iqr": difference / iqr if iqr > 0 else np.nan,
                "all_runs_median": np.median(all_targets[:, n, k]),
                "all_runs_q1": np.percentile(all_targets[:, n, k], 25),
                "all_runs_q3": np.percentile(all_targets[:, n, k], 75),
                "fast_median": fast_ref.kpi_median[n, k],
                "instruction": s6._instruction(n + 1, kpi, difference,
                                               cfg.KPI_UNITS.get(kpi, ""),
                                               reference="your reference lap"),
            })
    targets = pd.DataFrame(records)

    runs = pd.DataFrame([{"seed": r["seed"], "chained_lap_time": r["chained_lap_time"],
                          "support_violation": r["support_violation"],
                          "closure_violation": r["closure_violation"],
                          "lap_closure_gap_kmh": r["lap_closure_gap_kmh"]} for r in results])

    total_gain = ref_total - best["chained_lap_time"]
    feasible = best["support_violation"] + best["closure_violation"] == 0
    summary = {
        "driver": driver, "lap_filter": filter_report,
        "out_of_range_share": out_share,
        "reference_lap_id": str(ids[ref_i]),
        "reference_recorded_lap_time_s": float(recorded[ids[ref_i]]),
        "reference_chained_lap_time_s": ref_total,
        "optimized_run_seed": int(best["seed"]),
        "optimized_chained_lap_time_s": best["chained_lap_time"],
        "predicted_total_gain_s": total_gain,
        "epsilon_s": epsilon,
        "total_gain_within_model_error": bool(abs(total_gain) < epsilon),
        "optimized_lap_feasible": bool(feasible),
        "start_speed_kmh": fast_ref.v_entry_1,
        "seeds": args.seeds, "generations": generations,
    }

    lines = [f"Coaching report for driver {driver} (prototype, Section III.G.8)", ""]
    lines.append(f"Laps used: {filter_report['laps_after']} of {filter_report['laps_before']}.")
    lines.append(f"WARNING: {out_share:.0%} of your microsector rows have at least one input "
                 f"outside the range of the training laps; predictions there are less reliable."
                 if out_share > 0 else "All your inputs lie inside the range of the training laps.")
    lines.append("")
    lines.append(f"Your reference lap ({ids[ref_i]}, recorded {recorded[ids[ref_i]]:.3f} s) "
                 f"is predicted at {ref_total:.3f} s from a start of {fast_ref.v_entry_1:.1f} km/h.")
    lines.append(f"The optimized lap (seed {best['seed']}) is predicted at "
                 f"{best['chained_lap_time']:.3f} s: a gain of {total_gain:.3f} s.")
    if abs(total_gain) < epsilon:
        lines.append(f"This gain is smaller than the model's lap-time error "
                     f"(epsilon = {epsilon:.3f} s), so it is within the error of the model.")
    if not feasible:
        lines.append("NOTE: the optimized lap does not satisfy the feasibility constraints (G.6).")
    lines += ["", "Where to gain time (largest predicted gain first):"]
    for row in micro.itertuples():
        flag = "  (within model error)" if row.gain_within_model_error else ""
        lines.append(f"  Microsector {row.ms:>2} {row.ms_name:<20} {row.predicted_gain_s:+.3f} s{flag}")
    lines += ["", "What to change, by microsector:"]
    for row in micro.itertuples():
        lines.append(f"  Microsector {row.ms} ({row.ms_name}), predicted gain {row.predicted_gain_s:+.3f} s")
        for t in targets[targets["ms"] == row.ms].itertuples():
            lines.append(f"    - {t.instruction}")
    lines += ["", "These targets are judged by the surrogate model only and have not "
                  "been tested by driving them in ACC."]

    micro.to_csv(os.path.join(args.out, "coach_microsectors.csv"), index=False)
    targets.to_csv(os.path.join(args.out, "coach_targets.csv"), index=False)
    runs.to_csv(os.path.join(args.out, "coach_runs.csv"), index=False)
    with open(os.path.join(args.out, "coach_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    with open(os.path.join(args.out, "coach_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"\nFull report: {os.path.join(args.out, 'coach_report.txt')}")


if __name__ == "__main__":
    main()
