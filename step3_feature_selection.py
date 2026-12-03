"""
Step 3 - Microsector-level feature selection (Section III.E, Specific Objective 1).

All functions here use the TRAINING laps only.

    E.1  Pearson correlation filter
    E.2  one screening XGBoost model and TreeSHAP importance
         (Equations 3.1 and 3.2), then the top K control KPIs
    E.3  tables to report

The screening model exists only to rank the candidate KPIs. It is not the
surrogate model of Step 4 and is not used after this step.
"""

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

import config as cfg

TARGETS = ["dt", "v_exit"]          # microsector time and exit speed


# ---------------------------------------------------------------------------
# E.1  Correlation filter
# ---------------------------------------------------------------------------
def pearson_filter(train_rows, candidates):
    """
    Pearson correlation of every candidate KPI with microsector time and with
    exit speed over all training rows. A candidate is removed when |r| < 0.1
    for BOTH targets. A KPI that never varies has no correlation and is removed.

    Returns (table, list of KPIs that pass).
    """
    records = []
    for kpi in candidates:
        r_dt = train_rows[kpi].corr(train_rows["dt"])
        r_v = train_rows[kpi].corr(train_rows["v_exit"])
        strongest = max(abs(r_dt) if pd.notna(r_dt) else 0.0,
                        abs(r_v) if pd.notna(r_v) else 0.0)
        records.append({"kpi": kpi, "r_dt": r_dt, "r_v_exit": r_v,
                        "passes": bool(strongest >= cfg.PEARSON_MIN_ABS_R)})
    table = pd.DataFrame(records)
    kept = table.loc[table["passes"], "kpi"].tolist()
    return table, kept


# ---------------------------------------------------------------------------
# E.2  Screening model and TreeSHAP importance
# ---------------------------------------------------------------------------
def fit_screening_model(train_rows, kpis):
    """
    One XGBoost model with default hyperparameters (not tuned, no CV).
    Inputs: the remaining candidate KPIs, entry speed and microsector index.
    Outputs: microsector time and exit speed.
    """
    features = list(kpis) + ["v_entry", "ms"]
    model = XGBRegressor(random_state=cfg.MODEL_SEED, n_jobs=cfg.N_JOBS)
    model.fit(train_rows[features].to_numpy(dtype=float),
              train_rows[TARGETS].to_numpy(dtype=float))
    return model, features


def treeshap_values(model, train_rows, features):
    """
    TreeSHAP values of the screening model on the training rows.
    Returns an array of shape (rows, features, 2); the last axis is the target
    (0 = microsector time, 1 = exit speed).
    """
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(train_rows[features].to_numpy(dtype=float)))
    if values.shape != (len(train_rows), len(features), len(TARGETS)):
        raise ValueError(f"Unexpected SHAP array shape {values.shape}")
    return values


def importance_per_microsector(shap_values, train_rows, kpis):
    """
    Equations 3.1 and 3.2.

    I[y, n, k]  = mean |SHAP| of KPI k for target y over the training rows of
                  microsector n                                         (3.1)
    I~[n, k]    = 1/2 * ( I[dt, n, k] / sum_j I[dt, n, j]
                        + I[v,  n, k] / sum_j I[v,  n, j] )             (3.2)

    Entry speed and the microsector index are left out of the sums because
    they are not candidates (they are the last two feature columns).

    Returns (raw importance of shape (2, 19, n_kpis), normalized importance of
    shape (19, n_kpis)).
    """
    n_kpis = len(kpis)
    ms = train_rows["ms"].to_numpy()
    raw = np.zeros((len(TARGETS), cfg.N_MICROSECTORS, n_kpis))
    for n in range(1, cfg.N_MICROSECTORS + 1):
        in_microsector = ms == n
        # mean over rows of |phi|; keep only the KPI columns
        raw[:, n - 1, :] = np.abs(shap_values[in_microsector, :n_kpis, :]).mean(axis=0).T

    totals = raw.sum(axis=2, keepdims=True)
    share = np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)
    normalized = share.mean(axis=0)                      # average of the two targets
    return raw, normalized


def select_top_kpis(normalized, kpis):
    """
    Overall importance = mean of I~[n, k] over the 19 microsectors.
    The top K = 10 KPIs are kept; if fewer than ten candidates passed the
    correlation filter, all of them are kept and K is their number.

    Returns (ranking table of all screened KPIs, list of selected KPIs).
    """
    overall = normalized.mean(axis=0)
    ranking = (pd.DataFrame({"kpi": list(kpis), "overall_importance": overall})
               .sort_values("overall_importance", ascending=False)
               .reset_index(drop=True))
    k = min(cfg.TOP_K, len(kpis))
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking["selected"] = ranking["rank"] <= k
    selected = ranking.loc[ranking["selected"], "kpi"].tolist()
    return ranking, selected


# ---------------------------------------------------------------------------
# E.3  Table of per-microsector importance
# ---------------------------------------------------------------------------
def per_microsector_table(normalized, kpis, columns):
    """I~[n, k] of the given KPIs: one row per microsector, one column per KPI."""
    table = pd.DataFrame(normalized, columns=list(kpis))[list(columns)]
    table.insert(0, "ms_name", cfg.MICROSECTOR_ORDER)
    table.insert(0, "ms", np.arange(1, cfg.N_MICROSECTORS + 1))
    return table


def run(train_rows):
    """
    Whole of Section III.E. Returns a dict with the selected KPIs and every
    table that the chapter reports.
    """
    candidates = list(cfg.CANDIDATE_KPIS)
    pearson_table, kept = pearson_filter(train_rows, candidates)
    if not kept:
        raise ValueError("No candidate KPI passed the correlation filter.")

    model, features = fit_screening_model(train_rows, kept)
    shap_values = treeshap_values(model, train_rows, features)
    _, normalized = importance_per_microsector(shap_values, train_rows, kept)
    ranking, selected = select_top_kpis(normalized, kept)

    return {
        "selected_kpis": selected,
        "pearson_table": pearson_table,
        "ranking": ranking,
        "per_microsector_selected": per_microsector_table(normalized, kept, selected),
        "per_microsector_all": per_microsector_table(normalized, kept, kept),
    }
