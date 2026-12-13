"""
Step 1 - Data preprocessing (Section III.C).

    C.1  microsector segmentation (the 19 ordered microsectors); brake-event KPIs
         are zeroed where the brake pedal is never pressed (see load_segment_table)
    C.2  lap filtering
    C.3  training and test split by driver
    C.4  candidate control KPIs and their min-max scaling for the GA
    C.5  consistency of the measurements (coefficient of variation)

The output of this step is one table with one row per microsector of one lap
and these columns:

    driver, lap, lap_id, lap_time    identifiers and the recorded lap time
    ms, ms_name                      microsector index (1..19) and its name
    dt, v_entry, v_exit              microsector time, entry and exit speed
    <one column per candidate KPI>   driver inputs (short names from config)
    subset                           "train" or "test" (main dataset only)
"""

import numpy as np
import pandas as pd

import config as cfg


# ---------------------------------------------------------------------------
# C.1  Loading and microsector order
# ---------------------------------------------------------------------------
def load_segment_table(path):
    """Read the segment-level CSV and return the standardized table."""
    kpi_columns = list(cfg.CANDIDATE_KPIS.values())
    needed = [cfg.COL_DRIVER, cfg.COL_LAP, cfg.COL_LAP_TIME, cfg.COL_MICROSECTOR,
              cfg.COL_MICROSECTOR_TIME, cfg.COL_ENTRY_SPEED, cfg.COL_EXIT_SPEED]
    raw = pd.read_csv(path, usecols=needed + kpi_columns)

    rows = pd.DataFrame({
        "driver": raw[cfg.COL_DRIVER].astype(str).str.strip(),
        "lap": raw[cfg.COL_LAP].astype(str).str.strip(),
        "lap_time": raw[cfg.COL_LAP_TIME].astype(float),
        "ms_name": (raw[cfg.COL_MICROSECTOR].astype(str).str.strip()
                    .replace(cfg.MICROSECTOR_ALIASES)),
        "dt": raw[cfg.COL_MICROSECTOR_TIME].astype(float),
        "v_entry": raw[cfg.COL_ENTRY_SPEED].astype(float),
        "v_exit": raw[cfg.COL_EXIT_SPEED].astype(float),
    })
    for short_name, column in cfg.CANDIDATE_KPIS.items():
        rows[short_name] = raw[column].astype(float)

    # A brake event needs the brake pedal. In the main dataset, 312 of the 826
    # "Str 0-1 (Start)" rows (a flat-out straight) carry a brake length and duration
    # although the pedal is never pressed there (BRAKE _Max = 0); 88 % of them equal the
    # same lap's "Str 0-1 (End)" values exactly, i.e. the Paddock Hill braking was copied
    # into the other half of the straight. Brake-event KPIs are zeroed where the pedal
    # is never pressed (49 further rows over the other microsectors).
    no_pedal = rows["brake_max"] <= 0
    rows.loc[no_pedal, ["brake_length", "brake_duration", "trail_braking_duration"]] = 0.0

    unknown = sorted(set(rows["ms_name"]) - set(cfg.MICROSECTOR_ORDER))
    if unknown:
        raise ValueError(f"Unknown microsector names in {path}: {unknown}")

    index_of = {name: i + 1 for i, name in enumerate(cfg.MICROSECTOR_ORDER)}
    rows["ms"] = rows["ms_name"].map(index_of).astype(int)
    rows["lap_id"] = rows["driver"] + "|" + rows["lap"]

    # Keep the laps in file order and put each lap's microsectors in driving order.
    lap_position = {lap_id: i for i, lap_id in enumerate(pd.unique(rows["lap_id"]))}
    rows["_lap_position"] = rows["lap_id"].map(lap_position)
    rows = (rows.sort_values(["_lap_position", "ms"], kind="stable")
                .drop(columns="_lap_position")
                .reset_index(drop=True))

    ordered = ["driver", "lap", "lap_id", "lap_time", "ms", "ms_name",
               "dt", "v_entry", "v_exit"] + list(cfg.CANDIDATE_KPIS)
    return rows[ordered]


# ---------------------------------------------------------------------------
# C.2  Lap filtering
# ---------------------------------------------------------------------------
def lap_table(rows):
    """One row per lap: driver, lap time, sum of microsector times, first entry speed."""
    grouped = rows.groupby("lap_id", sort=False)
    laps = grouped.agg(
        driver=("driver", "first"),
        lap=("lap", "first"),
        lap_time=("lap_time", "first"),
        sum_dt=("dt", "sum"),
        n_rows=("ms", "size"),
        n_microsectors=("ms", "nunique"),
        v_entry_1=("v_entry", "first"),
    )
    return laps.reset_index()


def filter_laps(rows):
    """
    Remove invalid laps, then lap-time outliers (|z| > 3 across all laps).

    The dataset has no in-lap or out-lap flag. Such laps show up either as a
    lap-time mismatch or as a standing start, which are both checked here;
    for the external set, only timed laps should be exported from MoTeC.

    Returns the filtered table and a small report (dict) with the counts.
    """
    laps = lap_table(rows)
    n = cfg.N_MICROSECTORS

    incomplete = (laps["n_rows"] != n) | (laps["n_microsectors"] != n)
    mismatch = (laps["lap_time"] - laps["sum_dt"]).abs() > cfg.LAP_TIME_MISMATCH_TOLERANCE_S
    standing = laps["v_entry_1"] < cfg.STANDING_START_MAX_SPEED_KMH
    invalid = incomplete | mismatch | standing

    valid = laps[~invalid].copy()
    mean, sd = valid["lap_time"].mean(), valid["lap_time"].std(ddof=1)
    valid["z"] = (valid["lap_time"] - mean) / sd
    outlier = valid["z"].abs() > cfg.LAP_TIME_Z_LIMIT
    kept = valid[~outlier]

    report = {
        "laps_before": int(len(laps)),
        "drivers_before": int(laps["driver"].nunique()),
        "removed_incomplete": int(incomplete.sum()),
        "removed_lap_time_mismatch": int((mismatch & ~incomplete).sum()),
        "removed_standing_start": int((standing & ~mismatch & ~incomplete).sum()),
        "lap_time_mean_before_z_filter": float(mean),
        "lap_time_sd_before_z_filter": float(sd),
        "removed_z_outliers": int(outlier.sum()),
        "z_outlier_lap_ids": valid.loc[outlier, "lap_id"].tolist(),
        "laps_after": int(len(kept)),
        "drivers_after": int(kept["driver"].nunique()),
    }
    filtered = rows[rows["lap_id"].isin(set(kept["lap_id"]))].reset_index(drop=True)
    return filtered, report


# ---------------------------------------------------------------------------
# C.3  Training and test split by driver
# ---------------------------------------------------------------------------
def split_by_driver(rows):
    """
    70/30 split of the DRIVERS, so that no driver is in both sets and every
    lap stays whole. Adds the column "subset" ("train" or "test").
    """
    drivers = np.array(sorted(rows["driver"].unique()))
    rng = np.random.RandomState(cfg.SPLIT_SEED)
    shuffled = rng.permutation(drivers)
    n_train = int(round(cfg.TRAIN_FRACTION * len(drivers)))
    train_drivers = set(shuffled[:n_train])

    rows = rows.copy()
    rows["subset"] = np.where(rows["driver"].isin(train_drivers), "train", "test")
    return rows


# ---------------------------------------------------------------------------
# Helper: table -> arrays shaped (laps, microsectors, columns)
# ---------------------------------------------------------------------------
def to_lap_array(rows, columns):
    """
    Return the given columns as an array of shape (n_laps, 19, n_columns).
    The table must hold complete laps in driving order, as produced by
    load_segment_table() and filter_laps().
    """
    columns = list(columns)
    n = cfg.N_MICROSECTORS
    ms = rows["ms"].to_numpy().reshape(-1, n)
    if not (ms == np.arange(1, n + 1)).all():
        raise ValueError("Rows are not complete laps in driving order.")
    return rows[columns].to_numpy(dtype=float).reshape(-1, n, len(columns))


def lap_ids(rows):
    """Lap identifiers in the same order as to_lap_array()."""
    return rows["lap_id"].to_numpy().reshape(-1, cfg.N_MICROSECTORS)[:, 0]


# ---------------------------------------------------------------------------
# C.4  Min-max scaling of the KPIs for the GA
# ---------------------------------------------------------------------------
class GeneScaler:
    """
    Min-max scaling of each KPI in each microsector, fitted on the training
    laps. A gene value g in [0, 1] stands for

        value = minimum + g * (maximum - minimum)

    in that microsector. If a KPI has the same value in every training lap of
    a microsector (for example no braking on a straight), its range is zero:
    the gene is "inactive", it always decodes to that value and it is held at
    0 so that it adds nothing to the penalty term.
    """

    def __init__(self, kpis, minimum, maximum):
        self.kpis = list(kpis)
        self.minimum = np.asarray(minimum, dtype=float)      # (19, K)
        self.maximum = np.asarray(maximum, dtype=float)      # (19, K)
        self.span = self.maximum - self.minimum
        self.active = self.span > 0                          # (19, K)

    @classmethod
    def fit(cls, train_rows, kpis):
        values = to_lap_array(train_rows, kpis)              # (laps, 19, K)
        return cls(kpis, values.min(axis=0), values.max(axis=0))

    @property
    def n_genes(self):
        return self.minimum.size

    def encode(self, values):
        """Original units (..., 19, K) -> scaled genes (..., 19, K)."""
        safe_span = np.where(self.active, self.span, 1.0)
        scaled = (np.asarray(values, dtype=float) - self.minimum) / safe_span
        return np.where(self.active, scaled, 0.0)

    def decode(self, genes):
        """Scaled genes (..., 19, K) -> original units (..., 19, K)."""
        return self.minimum + np.asarray(genes, dtype=float) * self.span

    def to_table(self):
        """The scaling parameters as a table (saved with the results)."""
        records = []
        for n in range(self.minimum.shape[0]):
            for k, kpi in enumerate(self.kpis):
                records.append({"ms": n + 1, "ms_name": cfg.MICROSECTOR_ORDER[n],
                                "kpi": kpi, "train_min": self.minimum[n, k],
                                "train_max": self.maximum[n, k],
                                "active_gene": bool(self.active[n, k])})
        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# C.5  Consistency of the measurements
# ---------------------------------------------------------------------------
def kpi_consistency(rows, kpis):
    """
    Coefficient of variation (CV) of each KPI in each microsector.

    For every driver with at least two valid laps, CV = SD / |mean| of the KPI
    over that driver's laps in that microsector (sample SD). The CVs are then
    averaged over drivers. A driver whose mean is zero has no CV for that KPI
    and microsector and is left out of that average.

    Returns a table with one row per microsector and KPI.
    """
    kpis = list(kpis)
    laps_per_driver = rows.groupby("driver")["lap_id"].nunique()
    eligible = laps_per_driver[laps_per_driver >= 2].index
    data = rows[rows["driver"].isin(eligible)]

    grouped = data.groupby(["driver", "ms"])[kpis]
    mean = grouped.mean()
    sd = grouped.std(ddof=1)
    cv = sd / mean.abs().where(mean.abs() > 0)

    mean_cv = cv.groupby("ms").mean()
    n_drivers = cv.notna().groupby("ms").sum()

    table = (mean_cv.rename_axis(columns="kpi").stack().rename("mean_cv").to_frame()
             .join(n_drivers.rename_axis(columns="kpi").stack().rename("n_drivers"))
             .reset_index())
    table.insert(1, "ms_name", table["ms"].map(lambda n: cfg.MICROSECTOR_ORDER[n - 1]))
    return table
