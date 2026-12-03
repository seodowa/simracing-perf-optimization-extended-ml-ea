"""
Step 2 - Performance stratification (Section III.D).

K-Means clustering of the lap times of all valid laps of the main dataset.
The fastest cluster is the Fast reference whatever the value of k.

Only lap time is clustered, so labelling the test laps passes no KPI
information into training. Every Fast value that the GA uses is computed by
fast_reference() from the Fast-cluster TRAINING laps only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import config as cfg
from step1_preprocessing import to_lap_array


def _elbow_k(k_values, inertias):
    """
    Knee of the inertia curve: the point furthest from the straight line that
    joins the first and last points, after scaling both axes to [0, 1].
    """
    k = np.asarray(k_values, dtype=float)
    w = np.asarray(inertias, dtype=float)
    x = (k - k.min()) / (k.max() - k.min())
    y = (w - w.min()) / (w.max() - w.min())
    distance = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y
                      + x[-1] * y[0] - y[-1] * x[0])
    return int(k_values[int(np.argmax(distance))])


def _knee_distances(k_values, inertias):
    """Distance of every point of the scaled inertia curve from the chord (see _elbow_k)."""
    k = np.asarray(k_values, dtype=float)
    w = np.asarray(inertias, dtype=float)
    x = (k - k.min()) / (k.max() - k.min())
    y = (w - w.min()) / (w.max() - w.min())
    return np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0])


def choose_k(lap_times):
    """
    Fit K-Means for k = 2..8 and return (table, chosen k).
    The table has the inertia (for the Elbow method), the mean Silhouette
    coefficient of each k, and the combined rank (Section III.D); it is saved
    so that both curves can be plotted.

    Combined rule: each k is ranked by its Silhouette coefficient (highest
    first) and by its distance from the chord of the inertia curve (the knee
    measure of the Elbow method, largest first); the k with the smallest sum of
    the two ranks is chosen, and a tie goes to the higher Silhouette coefficient.
    """
    x = np.asarray(lap_times, dtype=float).reshape(-1, 1)
    records = []
    for k in cfg.K_RANGE:
        model = KMeans(n_clusters=k, init=cfg.KMEANS_INIT, n_init=cfg.KMEANS_N_INIT, max_iter=cfg.KMEANS_MAX_ITER,
                       random_state=cfg.KMEANS_SEED).fit(x)
        records.append({"k": k, "inertia": model.inertia_,
                        "silhouette": silhouette_score(x, model.labels_)})
    table = pd.DataFrame(records)

    k_silhouette = int(table.loc[table["silhouette"].idxmax(), "k"])
    k_elbow = _elbow_k(table["k"].to_numpy(), table["inertia"].to_numpy())
    table["best_by_silhouette"] = table["k"] == k_silhouette
    table["best_by_elbow"] = table["k"] == k_elbow

    table["knee_distance"] = _knee_distances(table["k"].to_numpy(), table["inertia"].to_numpy())
    table["rank_silhouette"] = table["silhouette"].rank(ascending=False)
    table["rank_elbow"] = table["knee_distance"].rank(ascending=False)
    table["rank_sum"] = table["rank_silhouette"] + table["rank_elbow"]
    best = table.sort_values(["rank_sum", "silhouette"], ascending=[True, False]).iloc[0]
    k_combined = int(best["k"])
    table["best_by_combined_rank"] = table["k"] == k_combined

    if cfg.K_SELECTION == "combined":
        chosen = k_combined
    elif cfg.K_SELECTION == "silhouette":
        chosen = k_silhouette
    elif cfg.K_SELECTION == "elbow":
        chosen = k_elbow
    else:
        chosen = int(cfg.K_SELECTION)
    table["chosen"] = table["k"] == chosen
    return table, chosen


def tier_names(k):
    """Names of the clusters from fastest to slowest."""
    if k == 2:
        return ["Fast", "Slow"]
    if k == 3:
        return ["Fast", "Medium", "Slow"]
    return ["Fast"] + [f"Tier {i}" for i in range(2, k)] + ["Slow"]


def cluster_laps(rows, k):
    """
    Cluster all valid laps by lap time into k tiers.
    Adds the columns "tier" and "is_fast" to the table and returns it together
    with a summary of the tiers.
    """
    laps = rows.drop_duplicates("lap_id")[["lap_id", "lap_time"]]
    x = laps["lap_time"].to_numpy().reshape(-1, 1)
    model = KMeans(n_clusters=k, init=cfg.KMEANS_INIT, n_init=cfg.KMEANS_N_INIT, max_iter=cfg.KMEANS_MAX_ITER,
                   random_state=cfg.KMEANS_SEED).fit(x)

    # Rank the clusters by their centre: rank 0 is the fastest.
    order = np.argsort(model.cluster_centers_.ravel())
    rank_of_label = {label: rank for rank, label in enumerate(order)}
    names = tier_names(k)
    tier = [names[rank_of_label[label]] for label in model.labels_]

    rows = rows.copy()
    rows["tier"] = rows["lap_id"].map(dict(zip(laps["lap_id"], tier)))
    rows["is_fast"] = rows["tier"] == "Fast"

    per_lap = rows.drop_duplicates("lap_id")
    summary = (per_lap.groupby("tier")
               .agg(laps=("lap_id", "size"), drivers=("driver", "nunique"),
                    lap_time_min=("lap_time", "min"),
                    lap_time_mean=("lap_time", "mean"),
                    lap_time_max=("lap_time", "max"))
               .reindex(names).reset_index())
    if "subset" in per_lap:
        for subset in ("train", "test"):
            counts = per_lap[per_lap["subset"] == subset].groupby("tier").size()
            summary[f"laps_{subset}"] = summary["tier"].map(counts).fillna(0).astype(int)
    return rows, summary


@dataclass
class FastReference:
    """Values taken from the Fast-cluster TRAINING laps (Section III.D)."""
    kpis: list
    n_laps: int
    v_entry_mean: np.ndarray        # (19,)   mean entry speed per microsector
    kpi_median: np.ndarray          # (19, K) median of each KPI, original units
    kpi_q1: np.ndarray              # (19, K)
    kpi_q3: np.ndarray              # (19, K)
    transition_median: np.ndarray   # (18, K) m[n, k] of Equation 3.7, scaled units

    @property
    def kpi_iqr(self):
        return self.kpi_q3 - self.kpi_q1

    @property
    def v_entry_1(self):
        """Fixed entry speed of microsector 1 for the coupled fitness function."""
        return float(self.v_entry_mean[0])


def fast_reference(rows, kpis, scaler):
    """
    Compute the Fast reference from the Fast-cluster training laps:

      - mean entry speed of every microsector (Equations 3.5 and 3.8);
      - median and quartiles of every selected KPI in every microsector
        (coaching targets and heat map);
      - m[n, k]: the median change of scaled KPI k from microsector n to n+1
        (penalty term, Equation 3.7).
    """
    fast = rows[(rows["subset"] == "train") & rows["is_fast"]]
    if fast.empty:
        raise ValueError("No Fast-cluster laps in the training set.")

    kpi_values = to_lap_array(fast, kpis)                   # (laps, 19, K)
    v_entry = to_lap_array(fast, ["v_entry"])[:, :, 0]       # (laps, 19)

    scaled = scaler.encode(kpi_values)                       # (laps, 19, K)
    changes = scaled[:, 1:, :] - scaled[:, :-1, :]           # (laps, 18, K)

    return FastReference(
        kpis=list(kpis),
        n_laps=kpi_values.shape[0],
        v_entry_mean=v_entry.mean(axis=0),
        kpi_median=np.median(kpi_values, axis=0),
        kpi_q1=np.percentile(kpi_values, 25, axis=0),
        kpi_q3=np.percentile(kpi_values, 75, axis=0),
        transition_median=np.median(changes, axis=0),
    )
