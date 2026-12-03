"""
Step 4 - Surrogate model (Section III.F, Specific Objective 2).

    F.1  one multi-output XGBoost regressor shared by all microsectors:
             (dt_n, v_exit_n) = f_ML(s_n, v_entry_n, n)          (Equation 3.3)
    F.2  grid search inside 10-fold cross-validation grouped by driver
    F.3  one evaluation on the test set (all laps, Fast-cluster laps, per microsector)
    F.4  lap rollout through the chain (Equation 3.4); its lap-time MAE is epsilon
    F.5  evaluation on the external test set, when it exists

The surrogate model only predicts one microsector from its inputs. Chaining
microsectors together is done by rollout() here and, inside the GA, by the
coupled fitness function in step5_ga_fitness.py.
"""

import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

import config as cfg
from step1_preprocessing import to_lap_array, lap_ids

TARGETS = ["dt", "v_exit"]


# ---------------------------------------------------------------------------
# F.1  The surrogate model
# ---------------------------------------------------------------------------
def microsector_time_reference(ms, dt):
    """Median recorded time of each microsector, shape (19,)."""
    table = pd.Series(np.asarray(dt, dtype=float)).groupby(np.asarray(ms)).median()
    return table.reindex(range(1, cfg.N_MICROSECTORS + 1)).to_numpy()


def to_model_targets(y, ms, dt_reference):
    """
    Targets as the model is trained on them. With the "relative" time target,
    the microsector time is divided by the median recorded time of that
    microsector (from the rows the model is fitted on), so a value of 1.0
    means "as long as the typical pass through this microsector". The exit
    speed is left in km/h. With the "absolute" target nothing is changed.
    """
    if dt_reference is None:
        return y
    y = np.array(y, dtype=float)
    y[:, 0] /= dt_reference[np.asarray(ms, dtype=int) - 1]
    return y


def from_model_targets(prediction, ms, dt_reference):
    """Model outputs back to seconds and km/h."""
    if dt_reference is None:
        return prediction
    prediction = np.array(prediction, dtype=float)
    prediction[:, 0] *= dt_reference[np.asarray(ms, dtype=int) - 1]
    return prediction


class SurrogateModel:
    """
    Predicts one microsector: inputs are the K selected control KPIs, the entry
    speed and the microsector index (1..19); outputs are the microsector time
    (s) and the exit speed (km/h).

    time_target = "absolute": the model is trained on the time in seconds.
    time_target = "relative": the model is trained on the time divided by the
    median time of that microsector in the training rows, and its output is
    multiplied back, so predict() always returns seconds.
    """

    def __init__(self, kpis, params, time_target=None):
        self.kpis = list(kpis)
        self.features = self.kpis + ["v_entry", "ms"]
        self.params = dict(params)
        self.time_target = time_target or cfg.SURROGATE_TIME_TARGET
        self.dt_reference = None
        self.model = None

    def fit(self, rows):
        ms = rows["ms"].to_numpy()
        y = rows[TARGETS].to_numpy(dtype=float)
        if self.time_target == "relative":
            self.dt_reference = microsector_time_reference(ms, y[:, 0])
        self.model = XGBRegressor(**self.params, random_state=cfg.MODEL_SEED,
                                  n_jobs=cfg.N_JOBS)
        self.model.fit(rows[self.features].to_numpy(dtype=float),
                       to_model_targets(y, ms, self.dt_reference))
        return self

    def set_threads(self, n_threads):
        """Threads used for prediction (1 inside parallel GA workers)."""
        self.model.get_booster().set_param({"nthread": n_threads})

    def predict_matrix(self, x):
        """x: (rows, K + 2) in the order of self.features. Returns (rows, 2)."""
        x = np.asarray(x, dtype=float)
        out = np.asarray(self.model.get_booster().inplace_predict(
            np.ascontiguousarray(x, dtype=np.float32))).reshape(-1, 2)
        return from_model_targets(out, x[:, -1], self.dt_reference)

    def predict(self, kpi_values, v_entry, ms):
        """
        kpi_values: (rows, K) in original units; v_entry: (rows,); ms: int or (rows,).
        Returns (dt, v_exit), each of shape (rows,).
        """
        kpi_values = np.asarray(kpi_values, dtype=float)
        rows = kpi_values.shape[0]
        x = np.empty((rows, len(self.features)))
        x[:, :-2] = kpi_values
        x[:, -2] = v_entry
        x[:, -1] = ms
        out = self.predict_matrix(x)
        return out[:, 0], out[:, 1]

    def predict_rows(self, rows):
        """Predict every row of a table with RECORDED entry speeds. Returns (rows, 2)."""
        return self.predict_matrix(rows[self.features].to_numpy(dtype=float))

    def save(self, path):
        """Save the XGBoost model; with the relative target also its time reference."""
        self.model.save_model(path)
        if self.dt_reference is not None:
            pd.DataFrame({"ms": np.arange(1, cfg.N_MICROSECTORS + 1),
                          "ms_name": cfg.MICROSECTOR_ORDER,
                          "median_time_s": self.dt_reference}).to_csv(
                os.path.splitext(path)[0] + "_time_reference.csv", index=False)


# ---------------------------------------------------------------------------
# F.2  Hyperparameter tuning
# ---------------------------------------------------------------------------
def _scaled_mae(y_true, y_pred, target_sd):
    """Mean over the two targets of MAE / SD (SD taken from the training folds)."""
    mae = np.abs(y_true - y_pred).mean(axis=0)
    return float(np.mean(mae / target_sd))


def tune(train_rows, kpis, log=print, time_target=None):
    """
    Grid search in 10-fold cross-validation grouped by driver.

    Every grid setting is scored by the mean over the validation folds of
    MAE(dt)/SD(dt) + MAE(v_exit)/SD(v_exit), halved, where each SD is computed
    on that fold's training part, so seconds and km/h weigh the same. With the
    relative time target the model is trained on relative times, but its
    predictions are converted back to seconds before scoring.

    For speed, one model with the largest number of trees is fitted for each
    combination of the other settings, and the smaller tree counts are scored
    from the first 200 or 500 trees of that model. Boosting adds trees one at
    a time, so this gives the same predictions as fitting 200 or 500 trees
    directly with the same seed.

    Returns (table of all settings with their CV score, best setting as a dict).
    """
    time_target = time_target or cfg.SURROGATE_TIME_TARGET
    features = list(kpis) + ["v_entry", "ms"]
    x = train_rows[features].to_numpy(dtype=float)
    y = train_rows[TARGETS].to_numpy(dtype=float)
    ms = train_rows["ms"].to_numpy()
    groups = train_rows["driver"].to_numpy()
    folds = list(GroupKFold(n_splits=cfg.CV_FOLDS).split(x, y, groups))

    grid = cfg.PARAM_GRID
    tree_counts = sorted(grid["n_estimators"])
    others = [k for k in grid if k != "n_estimators"]
    combos = list(itertools.product(*[grid[k] for k in others]))

    records = []
    started = time.time()
    for i, values in enumerate(combos, start=1):
        setting = dict(zip(others, values))
        fold_scores = {n: [] for n in tree_counts}
        for train_idx, valid_idx in folds:
            model = XGBRegressor(**setting, n_estimators=max(tree_counts),
                                 random_state=cfg.MODEL_SEED, n_jobs=cfg.N_JOBS)
            reference = (microsector_time_reference(ms[train_idx], y[train_idx, 0])
                         if time_target == "relative" else None)
            model.fit(x[train_idx], to_model_targets(y[train_idx], ms[train_idx], reference))
            target_sd = y[train_idx].std(axis=0, ddof=1)
            for n_trees in tree_counts:
                pred = from_model_targets(
                    model.predict(x[valid_idx], iteration_range=(0, n_trees)),
                    ms[valid_idx], reference)
                fold_scores[n_trees].append(_scaled_mae(y[valid_idx], pred, target_sd))
        for n_trees in tree_counts:
            records.append({**setting, "n_estimators": n_trees,
                            "cv_scaled_mae_mean": np.mean(fold_scores[n_trees]),
                            "cv_scaled_mae_sd": np.std(fold_scores[n_trees], ddof=1)})
        log(f"    grid {i}/{len(combos)} done ({time.time() - started:.0f} s)")

    table = (pd.DataFrame(records)
             .sort_values("cv_scaled_mae_mean").reset_index(drop=True))
    best = table.iloc[0][list(grid)].to_dict()
    best = {k: (int(v) if k in ("max_depth", "n_estimators", "min_child_weight") else float(v))
            for k, v in best.items()}
    return table, best


# ---------------------------------------------------------------------------
# F.3  Evaluation on rows with recorded entry speeds
# ---------------------------------------------------------------------------
def _metrics(y_true, y_pred):
    out = {}
    for j, target in enumerate(TARGETS):
        out[f"mae_{target}"] = mean_absolute_error(y_true[:, j], y_pred[:, j])
        out[f"r2_{target}"] = r2_score(y_true[:, j], y_pred[:, j]) if len(y_true) > 1 else np.nan
    out["rows"] = len(y_true)
    return out


def evaluate_rows(surrogate, rows, label):
    """
    MAE and R2 of dt and v_exit: over all given rows, over the Fast-cluster
    rows (if the table has the column "is_fast"), and per microsector.
    Returns (summary table, per-microsector table).
    """
    y_true = rows[TARGETS].to_numpy(dtype=float)
    y_pred = surrogate.predict_rows(rows)

    summary = [{"set": label, "laps": "all", **_metrics(y_true, y_pred)}]
    if "is_fast" in rows and rows["is_fast"].any():
        fast = rows["is_fast"].to_numpy()
        summary.append({"set": label, "laps": "Fast cluster",
                        **_metrics(y_true[fast], y_pred[fast])})

    per_ms = []
    for n in range(1, cfg.N_MICROSECTORS + 1):
        sel = rows["ms"].to_numpy() == n
        per_ms.append({"set": label, "ms": n, "ms_name": cfg.MICROSECTOR_ORDER[n - 1],
                       **_metrics(y_true[sel], y_pred[sel])})
    return pd.DataFrame(summary), pd.DataFrame(per_ms)


# ---------------------------------------------------------------------------
# F.4  Lap rollout (Equation 3.4)
# ---------------------------------------------------------------------------
def rollout(surrogate, kpi_values, v_entry_1):
    """
    Chain the surrogate model through whole laps.

        v_entry,1 = given;  (dt_n, v_exit,n) = f_ML(s_n, v_entry,n, n);
        v_entry,n+1 = v_exit,n;  T = sum of dt_n

    kpi_values: (laps, 19, K) in original units; v_entry_1: scalar or (laps,).
    Returns (dt of shape (laps, 19), v_exit of shape (laps, 19), T of shape (laps,)).
    """
    laps = kpi_values.shape[0]
    v = np.broadcast_to(np.asarray(v_entry_1, dtype=float), (laps,)).copy()
    dt = np.empty((laps, cfg.N_MICROSECTORS))
    v_exit = np.empty((laps, cfg.N_MICROSECTORS))
    for n in range(cfg.N_MICROSECTORS):
        dt[:, n], v_exit[:, n] = surrogate.predict(kpi_values[:, n, :], v, n + 1)
        v = v_exit[:, n]
    return dt, v_exit, dt.sum(axis=1)


def evaluate_rollout(surrogate, rows, label):
    """
    Roll out every lap from its recorded entry speed at microsector 1 and
    compare with the recording: MAE and R2 of lap time, and MAE of the speed
    at every boundary (the exit speed of each microsector).

    Returns (summary dict, per-boundary table, per-lap table).
    """
    kpi_values = to_lap_array(rows, surrogate.kpis)
    v_entry = to_lap_array(rows, ["v_entry"])[:, :, 0]
    v_exit_true = to_lap_array(rows, ["v_exit"])[:, :, 0]
    t_true = to_lap_array(rows, ["dt"])[:, :, 0].sum(axis=1)

    _, v_exit_pred, t_pred = rollout(surrogate, kpi_values, v_entry[:, 0])

    ids = lap_ids(rows)
    per_lap = pd.DataFrame({"set": label, "lap_id": ids,
                            "driver": [i.split("|")[0] for i in ids],
                            "lap_time_recorded": t_true,
                            "lap_time_rollout": t_pred,
                            "error": t_pred - t_true})
    if "is_fast" in rows:
        per_lap["is_fast"] = rows["is_fast"].to_numpy().reshape(-1, cfg.N_MICROSECTORS)[:, 0]

    summary = {"set": label, "laps": len(t_true),
               "lap_time_mae": mean_absolute_error(t_true, t_pred),
               "lap_time_r2": r2_score(t_true, t_pred) if len(t_true) > 1 else np.nan,
               "lap_time_mean_error": float(np.mean(t_pred - t_true)),
               "boundary_speed_mae_mean": float(np.abs(v_exit_pred - v_exit_true).mean())}
    per_boundary = pd.DataFrame({
        "set": label,
        "boundary_after_ms": np.arange(1, cfg.N_MICROSECTORS + 1),
        "ms_name": cfg.MICROSECTOR_ORDER,
        "speed_mae_kmh": np.abs(v_exit_pred - v_exit_true).mean(axis=0),
    })
    return summary, per_boundary, per_lap


# ---------------------------------------------------------------------------
# F.5  External test set
# ---------------------------------------------------------------------------
def out_of_range_share(surrogate, train_rows, rows):
    """
    Share of rows in which any input (a selected KPI or the entry speed) lies
    outside its range in the training rows of the same microsector.
    """
    columns = surrogate.kpis + ["v_entry"]
    low = train_rows.groupby("ms")[columns].min()
    high = train_rows.groupby("ms")[columns].max()
    values = rows[columns].to_numpy(dtype=float)
    lo = low.loc[rows["ms"]].to_numpy()
    hi = high.loc[rows["ms"]].to_numpy()
    outside = (values < lo) | (values > hi)
    return float(outside.any(axis=1).mean())


def evaluate_external(surrogate, train_rows, external_rows):
    """
    Same metrics as the test set, pooled and for each driver, plus the
    out-of-range share. Returns a dict of tables.
    """
    pooled_rows, pooled_ms = evaluate_rows(surrogate, external_rows, "external (pooled)")
    pooled_roll, pooled_boundary, pooled_laps = evaluate_rollout(
        surrogate, external_rows, "external (pooled)")
    pooled_roll["out_of_range_share"] = out_of_range_share(surrogate, train_rows, external_rows)

    per_driver = []
    for driver, part in external_rows.groupby("driver", sort=True):
        rows_summary, _ = evaluate_rows(surrogate, part, driver)
        roll, _, _ = evaluate_rollout(surrogate, part, driver)
        record = {"driver": driver,
                  **rows_summary.iloc[0].drop(["set", "laps"]).to_dict(),
                  **{k: v for k, v in roll.items() if k != "set"},
                  "out_of_range_share": out_of_range_share(surrogate, train_rows, part)}
        per_driver.append(record)

    return {"rows": pooled_rows, "per_microsector": pooled_ms,
            "rollout": pd.DataFrame([pooled_roll]), "boundary": pooled_boundary,
            "laps": pooled_laps, "per_driver": pd.DataFrame(per_driver)}
