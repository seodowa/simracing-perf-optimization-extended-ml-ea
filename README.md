# Chapter III pipeline: microsector-chained surrogate model and coupled fitness

Python implementation of Chapter III ("III. Methodology", Potential Thesis paper tab).
One entry point (`main.py`) runs every step; each step is its own module.

| File | Chapter III section | What it does |
|---|---|---|
| `config.py` | all | Every setting in one place. Each value names its source (Chapter III section, Hojaji et al., or a dated decision); values marked `OPEN` still need one. |
| `step1_preprocessing.py` | C.1 to C.5 | Loads the segment-level CSV, orders the 19 microsectors, filters laps (invalid laps, then lap time \|z\| > 3), splits 70/30 by driver, min-max gene scaling, CV consistency table |
| `step2_stratification.py` | D | K-Means on lap time with k = 3, following Hojaji et al. (2026, Sec. 3.3), Fast reference from Fast-cluster **training** laps |
| `step3_feature_selection.py` | E | Pearson filter (\|r\| < 0.1 for both targets), one screening XGBoost model, TreeSHAP (Eq. 3.1, 3.2), top K = 10 |
| `step4_surrogate.py` | F | Surrogate model (Eq. 3.3; time target relative to the microsector median), grid search in driver-grouped 10-fold CV, test evaluation, lap rollout (Eq. 3.4) and epsilon, optional external evaluation |
| `step5_ga_fitness.py` | G | Hojaji et al. (2026) GA in DEAP, penalty P (Eq. 3.7), coupled fitness (Eq. 3.5, 3.6), microsector-independent fitness (Eq. 3.8), feasibility constraints shared by both (support constraint `SupportGuard`, Eq. 3.9; lap closure `LapClosure`, Eq. 3.10; Deb's feasibility rule) |
| `step6_comparison.py` | H, G.7 | 30 paired seeds x 2 fitness functions, re-scoring by the chained surrogate model, overstatement gap, Wilcoxon + rank-biserial, per-gene Wilcoxon + Holm, uncertainty band with the H.3 rule repeated in each fold model (H.5), plausibility checks (H.6), both fitness functions scored on recorded test laps (H.7), coaching targets |
| `plots.py` | IV | Figures drawn from the saved CSVs |
| `main.py` | all | Runs steps 1 to 6 and writes every table, figure and the model to `--out`, plus `prototype_bundle.pkl` for the prototype |
| `coach.py` | G.8 | Prototype: coaching report for one driver from their own laps (needs `prototype_bundle.pkl` from `main.py`) |

The surrogate model (`SurrogateModel` in step 4) only predicts one microsector.
The two fitness functions (`CoupledFitness`, `IndependentFitness` in step 5) are
separate classes that call the same surrogate model; they differ only in how each
microsector's entry speed is set.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# smoke test (about 15 s): one grid setting, 3 seeds, 20 generations
python main.py --data "segment level data behaviour.csv" --out results_quick --quick

# full run
python main.py --data "segment level data behaviour.csv" --out results

# with the external test set (once it is collected and exported)
python main.py --data "segment level data behaviour.csv" --external external_laps.csv --out results

# re-run the GA part without repeating the grid search
python main.py --data "segment level data behaviour.csv" --params results/best_params.json --out results_2

# Chapter III as first written (before the settings added after the first run)
python main.py --data "segment level data behaviour.csv" --out results_as_written --as-written

# sensitivity runs: looser tolerance of the support constraint
python main.py --data "segment level data behaviour.csv" --params results/best_params.json --support-percentile 75 --out results_p75
python main.py --data "segment level data behaviour.csv" --params results/best_params.json --support-percentile 95 --out results_p95
```

`--data` is the raw supplementary file `segment level data behaviour.csv` of
Hojaji et al. (2024b), 826 laps from 166 drivers (Section III.B.1). The lap
filter of step 1 (Section III.C.2) removes the invalid laps and the |z| > 3
outliers itself, leaving 813 laps from 164 drivers.
`--external` must be a CSV with the same columns as `--data` (the same MoTeC
workspace and export). It is optional; without it, step F.5 is skipped. External
laps are never used for training, feature selection or tuning.

Other options: `--seeds` (default 30), `--generations` (default 200), `--jobs`
(parallel GA processes, default all cores).

Written with Python 3.13; library versions are in `requirements.txt`.

## Prototype: coaching report for one driver (Section G.8)

`coach.py` takes one driver's laps, searches for an optimized lap with the GA
and the trained surrogate model, and reports where in the lap the driver can
gain time and which inputs to change.

### 1. Set up (once)

```bash
cd chained_surrogate_pipeline
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the model with main.py (once)

```bash
python main.py --data "segment level data behaviour.csv"
```

This also saves `results/prototype_bundle.pkl`: the trained surrogate model,
gene scaling, Fast reference, support and closure tolerances, epsilon and the
per-microsector test MAE. Nothing is refitted by `coach.py`. Results folders
made before 2026-12-03 do not contain this file, so `main.py` must be run again
with this code. `python main.py --quick` makes a bundle in about 15 s for
trying the prototype out; its numbers are only rough.

### 3. Run the coach on a driver's laps

```bash
python coach.py --driver D_071_test_laps.csv                 # example: held-out test driver D_071
python coach.py --driver my_laps.csv --model results/prototype_bundle.pkl --out coach_report
python coach.py --driver all_laps.csv --driver-id D_071      # file with several drivers
```

Or in the browser: `streamlit run app.py`, upload the CSV, choose the driver and
click Run coach. The app runs `coaching_algorithm.py` (a copy of `coach.py` that
reports each GA generation) with the default options and shows the report and a live
convergence chart. After a run, the same page shows a MoTeC-style workspace: a map of
Brands Hatch GP with both laps' estimated car positions and brake zones (plus an estimated
racing line per lap, from each corner's apex radius, between the centre line and the theoretical line), stacked traces
(speed, brake, throttle, steering, time gained) with a cursor synced to the map, the
microsectors ranked by predicted gain, and every input change for the selected
microsector. The last run is saved under `coach_runs/` and comes back after a refresh.

The track outline (`track/BrandsHatch.csv`) and the theoretical line
(`track/BrandsHatch_raceline.csv`, their minimum-curvature race line: computed, not driven)
are from the TUMFTM racetrack-database
(<https://github.com/TUMFTM/racetrack-database>, LGPL-3.0). `track_map.py` aligns it to
the telemetry's lap distance (3904.5 m outline vs 3911.0 m data; heading change per
microsector matches the recorded yaw rate with RMSE 5.8 deg); `python track_map.py`
repeats that check. Positions and brake zones inside a microsector are estimates,
because the data hold one row per microsector.

The input is a segment-level CSV with the same columns as the main dataset,
exported and processed like the external test set (Section B.2). Give the full
path if the file is not in the code folder. A run takes about a minute on four
cores.

| Option | Default | Meaning |
|---|---|---|
| `--driver` | (required) | the driver's segment-level CSV |
| `--driver-id` | none | which driver to coach, if the CSV holds several |
| `--model` | `results/prototype_bundle.pkl` | bundle saved by `main.py` |
| `--out` | `coach_report` | output folder |
| `--jobs` | `N_JOBS` in config.py | parallel processes; `-1` = all cores |
| `--seeds` | 30 | GA seeds (H.1); keep the default for real use |
| `--generations` | the bundle's setting (200) | GA generations; keep the default for real use |
| `--start` | `training` | initial population; `driver` was tested and is not used (see below) |

### 4. What it does

1. Lap filter of Section C.2.
2. Out-of-range share of the driver's rows (F.5), shown as a warning only.
3. GA of Section G.1 with the coupled fitness, the penalty term and the
   feasibility constraints of G.6, unchanged, with the 30 seeds of H.1, the
   Fast-cluster entry speed for microsector 1, and the initial population
   drawn from the training laps as in G.2.
4. Optimized lap = best lap of the low-median run by chained lap time (G.7).
5. Reference lap = the driver's low-median lap by recorded lap time, chained
   from the same start speed, so both laps are scored by the same model.
6. Report: predicted gain per microsector (reference minus optimized), ranked
   from the largest; gains smaller than that microsector's test MAE are
   flagged; the total gain is compared with epsilon.

A start from the driver's own laps (`--start driver`) was tested and not used:
on test driver D_071, 0 of 30 runs met the constraints within 200 generations,
because only 2 of 238 test laps satisfy S + C = 0. The optimized lap therefore
does not depend on the driver; the advice is personal through the comparison
with the driver's own reference lap.

### 5. Outputs (in `--out`)

| File | Contents |
|---|---|
| `coach_report.txt` | the report: out-of-range warning, predicted reference and optimized lap times, total gain vs epsilon, microsectors ranked by predicted gain, one instruction per KPI per microsector |
| `coach_microsectors.csv` | per microsector: chained times and exit speeds of both laps, predicted gain, test MAE, flag, recorded time |
| `coach_targets.csv` | per microsector and KPI: optimized value, the driver's value, difference, difference / Fast IQR, median and IQR across the 30 runs, Fast median, instruction |
| `coach_runs.csv` | every GA run: seed, chained lap time, S, C, lap closure gap |
| `coach_summary.json` | the numbers of the report |

Brake length, throttle duration, time to peak steering and throttle release
have no documented unit, so their instructions print without one.

The advice is judged by the surrogate model only; it has not been tested by
driving it in ACC (G.7).

## Outputs (in `--out`)

| File | Content |
|---|---|
| `run_log.txt`, `summary.json` | Log and the key numbers of the run |
| `step1_laps_and_split.csv` | Every valid lap, its driver and train/test subset |
| `step1_kpi_consistency_cv.csv` | Mean CV per KPI and microsector (C.5) |
| `step2_k_selection.csv`, `fig_step2_k_selection.png` | Only when `--k` is a rule (elbow, silhouette, combined); not produced by the default run |
| `step2_tiers.csv` | Laps, drivers and lap-time range of each cluster |
| `step3_pearson_filter.csv` | r with microsector time and exit speed, pass/fail |
| `step3_kpi_ranking.csv` | Overall importance and the selected K |
| `step3_importance_per_microsector.csv`, `fig_step3_importance.png` | Eq. 3.2 for the selected KPIs in each microsector |
| `step4_cv_grid.csv`, `best_params.json` | Grid-search scores and the chosen setting |
| `surrogate_model.json`, `surrogate_model_time_reference.csv` | The refitted surrogate model (XGBoost format) and, for the relative time target, the median time of each microsector that converts its output back to seconds |
| `step4_test_metrics*.csv` | MAE and R2: all test laps, Fast-cluster test laps, per microsector |
| `step4_rollout_*.csv` | Lap rollout: lap-time MAE (= epsilon) and R2, boundary speed MAE, per lap |
| `step4_external_*.csv` | Only with `--external`: pooled, per driver, out-of-range share |
| `step5_gene_scaling.csv`, `step5_fast_reference.csv` | Gene ranges and Fast-reference values |
| `step5_support_tolerance.csv` | Tolerance of the support constraint in each microsector |
| `step6_runs.csv` | Every run: fitness, own lap time, P, support violation S (own and chained), chained lap time, overstatement gap, lap closure gap |
| `step6_convergence.csv`, `fig_step6_convergence.png` | Best fitness per generation, median and IQR across seeds |
| `step6_lap_time_pairs.csv` | Paired re-scored lap times per seed |
| `step6_target_comparison.csv`, `fig_step6_target_heatmap.png` | Per-gene Wilcoxon, Holm, rank-biserial, heat map |
| `step6_changed_targets_per_microsector.csv` | Number of changed targets per microsector |
| `step6_targets_per_run.csv`, `step6_coaching_targets.csv` | Optimized KPIs vs the fast-lap median, with instructions |
| `step6_best_lap_profiles.csv` | Chained time and exit speed of every best lap per microsector |
| `step6_best_genes_scaled.csv` | Scaled genes of every best lap |
| `step6_plausibility_per_run.csv`, `step6_plausibility_summary.csv` | H.6: every best lap against the fastest recorded microsector times and highest recorded exit speeds of the training laps; fitness gain over the initial population |
| `step6_scoring_on_recorded_laps.csv` | H.7: recorded test laps scored by both fitness functions (no penalty term) against their recorded lap times |

## Settings added after the first full run (now in Chapter III)

Run as Chapter III was first written, the GA found combinations of KPI values
that no recorded lap contains, and the surrogate model predicted lap times of
66 to 74 s for them (fastest recorded lap: 85.05 s; Section III.G.6). The
settings below, now part of Chapter III, are ON by default. `--as-written`
turns the first three off to reproduce that run.

| Switch in `config.py` | Default (Chapter III) | As first written |
|---|---|---|
| `SURROGATE_TIME_TARGET` | `"relative"` (F.1, Eq. 3.3) | `"absolute"`: seconds |
| `SUPPORT_GUARD` | On: support constraint S (G.6, Eq. 3.9), tau_n = median training nearest-neighbour distance, Deb's (2000) feasibility rule | Off |
| `GA_INITIALIZATION` | `"recorded_laps"` (G.2) | `"random"` |
| `LAP_CLOSURE_CONSTRAINT` | On: lap closure C (G.6, Eq. 3.10), tau_c = 95th percentile over Fast-cluster training laps | (added 2026-11-28) |
| `FOLD_UNCERTAINTY` | On: ten fold models as judges (H.5) | (added 2026-11-28) |

`--support-percentile 75` and `95` run the tolerance sensitivity of H.6.
`SUPPORT_INCLUDE_ENTRY_SPEED = False` and `SUPPORT_MODE = "penalty"` exist only
to repeat the preliminary tests mentioned in G.6; Chapter III does not use them.

## Choices and their sources (all in `config.py`)

1. **k = 3**, following the three performance levels of Hojaji et al. (2026, Sec. 3.3) (fas, 2026-12-03). No Elbow or Silhouette check is run.
2. **Ten channel statistics** (Table 3.4), 18 candidates in total.
3. **Steering reversal rate** uses the mean of the `steering reversal rate per sector` channel, defined in the channel table of Hojaji et al. (2024b) as the frequency of lane deviations within a lap segment (count) (fas, 2026-12-03).
4. **Lap filter** (C.2, fas, 2026-12-03). Lap-time mismatch: recorded lap time differs from the sum of microsector times by more than 1 s (the mismatched laps differ by at least 35 s, valid laps by at most 0.004 s). Standing start: first-microsector entry speed below 50 km/h (standing starts 23.5 to 33.5 km/h, slowest flying lap 59.0 km/h). On the raw file: 5 mismatches, 4 standing starts, then 4 |z| > 3 outliers, 826 to 813 laps.
5. **Seeds** (Section III.I). Driver split, K-Means and XGBoost use seed 42; the GA uses seeds 1 to 30. K-Means settings follow Hojaji et al. (2024b, Sec. 3.1): k-means++, `n_init = 2`, `max_iter = 1000`, random state 42 (III.D).
6. **Mutation.** Every offspring goes to the Gaussian mutation operator, which changes each gene with probability 0.15 (G.1, per-gene reading).
7. **Genes with no range** decode to their constant value and are held at 0. On the main dataset all 190 genes have a range, so this has no effect.
8. **|median| > epsilon** (H.3, fas, 2026-12-03).
9. **Untestable genes** (every paired difference zero) get p = 1 in the Holm adjustment (H.4, fas, 2026-12-03).
10. **Coaching targets** (G.7, fas, 2026-12-03): the best lap of the median run, i.e. the low-median run by re-scored lap time (the 15th of 30), for each variant (Ivković et al., 2022), with the median and IQR of each target across all 30 runs alongside. Every run's targets are also saved.
11. **Out-of-range share** (F.5) compares each external row with the training range of the same microsector, for the K KPIs and the entry speed.
12. **CV table** (C.5) uses all valid laps of the main dataset and |mean| in the denominator, because some KPIs are negative.
13. **KPI units** from the channel table of Hojaji et al. (2024b): brake and throttle %, steering degrees, braking and trail-braking duration s. Brake length, throttle duration, time to peak steering and throttle release are left without units (fas, 2026-12-03): not in the table, and the data do not fit seconds.
14. **Grid-search shortcut.** For each combination of the other settings, one model with 1,000 trees is fitted per fold and the 200- and 500-tree scores come from its first trees. This gives the same predictions as fitting those models separately (checked 2026-12-03).
15. **Recorded lap time** in F.4 and H.7 is the sum of the lap's recorded microsector times (F.4).

## Brake-event cleaning (2026-12-13)

`step1_preprocessing.load_segment_table` now sets brake length, brake duration and
trail-braking duration to 0 in every row where the brake pedal is never pressed
(`BRAKE _Max` = 0). In the main dataset, 312 of the 826 rows of microsector 19
(Str 0-1 (Start), a flat-out straight: no pedal on 92 % of laps) carried a brake length
and duration anyway. In 88 % of them the values equal the same lap's microsector 1 (the
Paddock Hill braking) exactly, so they were copied into the other half of the straight.
They appeared on 88 % of the fastest-quartile laps against 21 % of the others, so the
surrogate model used them as a marker of a fast lap and the GA asked for about 145 m of
braking on the straight. 49 more rows over the other microsectors are affected.

Default run before and after the cleaning (30 paired seeds; the tables below are older
runs and keep their own numbers):

| | Before | After |
|---|---|---|
| Selected KPIs | same 10 | same 10, different rank order |
| Lap rollout, lap-time MAE (epsilon) | 2.058 s | 2.013 s |
| Coupled / independent re-scored lap time | 85.92 s / 86.68 s | 85.99 s / 86.75 s |
| Paired difference (independent minus coupled) | 0.77 s | 0.67 s |
| Wilcoxon p; rank-biserial | 3.7e-9; 0.996 | 6.5e-6; 0.959 |
| Difference larger than epsilon; robust | no; no | no; no |
| Targets changed after Holm (of 190) | 34 | 23 |

## Results on the main dataset (runs of 2026-11-16, before the lap-closure constraint and the uncertainty band; see code/results_panel_runs_2026-11-30.zip for the current runs)

The same for every run below:

| Item | Result |
|---|---|
| Valid laps after filtering | 813 laps, 164 drivers (train 115 drivers / 575 laps, test 49 drivers / 238 laps) |
| Clusters | k = 3; Fast cluster 392 laps (85.0 to 94.6 s), 271 of them training laps |
| Correlation filter | 17 of 18 candidates pass (trail-braking duration is removed) |
| Selected KPIs (in rank order) | throttle_mean, brake_mean, brake_duration, abs_steer_mean, throttle_duration, abs_steer_max, brake_length, steering_reversal_rate, steer_peak_time, throttle_release |
| Best grid setting | max_depth 7, learning_rate 0.03, n_estimators 1000, subsample 0.8, min_child_weight 1 (at the edge of the grid; the same for both time targets) |
| Reference values | fastest recorded lap 85.05 s; sum of the fastest recorded time of every microsector over the training laps 82.06 s |

Surrogate model on the test set:

| | Time target in seconds (as written) | Relative time target |
|---|---|---|
| Microsector time, all test laps | MAE 0.180 s, R2 0.965 | MAE 0.152 s, R2 0.965 |
| Exit speed, all test laps | MAE 4.49 km/h, R2 0.938 | MAE 4.49 km/h, R2 0.938 |
| Microsector time, Fast-cluster test laps | MAE 0.090 s, R2 0.993 | MAE 0.071 s, R2 0.997 |
| Lap rollout, lap-time MAE (epsilon) | 1.966 s (Fast-cluster test laps 1.015 s) | 2.058 s (Fast-cluster test laps 0.883 s) |

GA comparison, 30 paired seeds (medians across seeds):

| | As written (`--as-written`) | Default | `--support-percentile 75` | `--support-percentile 95` |
|---|---|---|---|---|
| Coupled, re-scored lap time | 68.42 s | 85.92 s | 85.48 s | 83.15 s |
| Independent, re-scored lap time | 86.10 s | 86.68 s | 85.98 s | 83.47 s |
| Paired difference (independent minus coupled) | 15.95 s | 0.77 s | 0.58 s | 0.35 s |
| Wilcoxon p; rank-biserial | 1.9e-9; 1.000 | 3.7e-9; 0.996 | 2.0e-6; 0.888 | 0.011; 0.527 |
| Difference larger than epsilon | yes | no | no | no |
| Targets changed after Holm (of 190) | 14 | 33 | 23 | 4 |
| Fitness gain over the initial population, coupled | not comparable (random start) | 0.22 | 0.63 | 3.05 |
| Coupled best laps: time below the fastest recorded microsector times | 14.72 s | 0.03 s | 0.13 s | 0.91 s |
| Coupled best laps: largest exit speed above the recorded maximum | 16.6 km/h | 1.3 km/h | 4.3 km/h | 16.2 km/h |
| Lap closure gap, coupled | -80.4 km/h | +3.5 km/h | +3.9 km/h | +5.4 km/h |

Recorded Fast-cluster test laps (121) scored by both fitness functions, default
setting: lap-time MAE 0.90 s (coupled) against 1.32 s (independent), Spearman
correlation with the recorded lap time 0.85 against 0.70, coupled closer in 79
laps, Wilcoxon p = 5.9e-7.

What these runs show:

1. As written, the optimized laps are not credible: every coupled best lap is
   below 82.06 s, and the laps end about 80 km/h below the fixed entry speed.
2. With the added settings the optimized laps are close to the best recorded
   laps. The tighter the guard, the less the GA improves on its starting laps;
   the looser it is, the further the laps go beyond the recorded limits.
3. With the guard on, the difference in re-scored lap time between the two
   fitness functions is statistically significant but smaller than epsilon at
   every tolerance, so by the rule in Section H.3 it does not count as
   meaningful.
4. Scored on recorded laps, the coupled fitness function is the more accurate
   of the two.

With the guard on but the time target left in seconds, the coupled best laps
are 84.98 s (difference 1.58 s, epsilon 1.97 s) and fall 0.79 s below the
fastest recorded microsector times, so the guard alone is not enough.

Run time on 4 cores: grid search about 8 min, the 60 GA runs 6.5 to 9 min.
