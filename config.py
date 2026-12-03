"""
Settings for the whole pipeline (Chapter III).

Everything that the methodology fixes is written here once, so that the step
modules contain no magic numbers. Each value names its source: a section of
Chapter III, Hojaji et al. (2024b, 2026), or a decision recorded with its date.
Values marked

    # OPEN

have no source yet and are waiting for a decision.
"""

# ---------------------------------------------------------------------------
# Input columns of the segment-level CSV (Hojaji et al., 2024b)
# ---------------------------------------------------------------------------
COL_DRIVER = "PID"
COL_LAP = "Lap"
COL_LAP_TIME = "LapTime"
COL_MICROSECTOR = "Sector"          # the file calls a microsector "Sector"
COL_MICROSECTOR_TIME = "SectorTime"
COL_ENTRY_SPEED = "SPEED kmh_Start"  # speed at the start of the microsector
COL_EXIT_SPEED = "SPEED kmh_End"     # speed at the end of the microsector

# The 19 microsectors in driving order (Section III.C.1): 9 corners and
# 10 straights, with the start/finish straight split into its end part
# (first microsector of a lap) and its start part (last microsector).
MICROSECTOR_ORDER = [
    "Str 0-1 (End)",
    "Turn 1", "Str 1-2",
    "Turn 2", "Str 2-3",
    "Turn 3", "Str 3-4",
    "Turn 4", "Str 4-5",
    "Turn 5", "Str 5-6",
    "Turn 6", "Str 6-7",
    "Turn 7", "Str 7-8",
    "Turn 8", "Str 8-9",
    "Turn 9",
    "Str 0-1 (Start)",
]
N_MICROSECTORS = len(MICROSECTOR_ORDER)

# Spelling variants found in the raw file, mapped to the names above.
MICROSECTOR_ALIASES = {"Str 0-1(End)": "Str 0-1 (End)"}

# ---------------------------------------------------------------------------
# Candidate control KPIs (Section III.C.4, Table 3.4)
# short name -> column in the CSV
# ---------------------------------------------------------------------------
# The eight driver-input KPIs computed in the dataset.
DATASET_KPIS = {
    "brake_length": "Brake_length_Avg",
    "brake_duration": "Brake_duration_Avg",
    "trail_braking_duration": "Trail_braking_duration_Avg",
    "throttle_duration": "Throttle_duration_Avg",
    "throttle_application_speed": "Throttle application speed_Avg",
    "throttle_release": "Throttle release application_Avg",
    "steer_peak_value": "Steer_Peakvalue_Avg",
    "steer_peak_time": "Steer_PeakTime_Avg",
}

# The ten summary statistics of the driver-input channels (Table 3.4).
CHANNEL_STAT_KPIS = {
    "brake_max": "BRAKE _Max",
    "brake_mean": "BRAKE _Avg",
    "throttle_max": "THROTTLE _Max",
    "throttle_mean": "THROTTLE _Avg",
    "full_throttle_share": "isWOT_Avg",
    "abs_steer_max": "abs Steerangle_Max",
    "abs_steer_mean": "abs Steerangle_Avg",
    "abs_steer_sd": "abs Steerangle_Std Dev",
    # Mean of the per-microsector channel "steering reversal rate per segment",
    # defined in the channel table of Hojaji et al. (2024b) as the frequency of
    # lane deviations within a lap segment, unit: count (fas, 2026-12-03).
    "steering_reversal_rate": "steering reversal rate per sector_Avg",
    "lowest_gear": "GEAR no_Min",
}

CANDIDATE_KPIS = {**DATASET_KPIS, **CHANNEL_STAT_KPIS}

# Units for the coaching sentences, from the channel table of Hojaji et al.
# (2024b, "Description of main telemetry channels"): brake and throttle in %,
# steering angle in degrees, braking and trail-braking duration in s. Units of
# brake length, throttle duration, time to peak steering and throttle release
# are left blank (fas, 2026-12-03): the table does not list them and the data
# do not fit seconds.
KPI_UNITS = {
    "brake_max": "%", "brake_mean": "%",
    "throttle_max": "%", "throttle_mean": "%",
    "abs_steer_max": "deg", "abs_steer_mean": "deg", "abs_steer_sd": "deg",
    "brake_duration": "s", "trail_braking_duration": "s",
}

# ---------------------------------------------------------------------------
# Lap filtering (Section III.C.2)
# ---------------------------------------------------------------------------
# Section III.C.2 (decided by fas, 2026-12-03): a lap is a lap-time mismatch
# when its recorded lap time differs from the sum of its microsector times by
# more than 1 s. In the main dataset the mismatched laps differ by at least 35 s
# and the valid laps by at most 0.004 s.
LAP_TIME_MISMATCH_TOLERANCE_S = 1.0

# Section III.C.2 (decided by fas, 2026-12-03): a lap is a standing start when
# it enters microsector 1 below 50 km/h. In the main dataset the standing starts
# (among laps without a lap-time mismatch) enter at 23.5 to 33.5 km/h, and the
# slowest flying lap enters at 59.0 km/h.
STANDING_START_MAX_SPEED_KMH = 50.0

LAP_TIME_Z_LIMIT = 3.0              # |z| > 3 on lap time, across all laps

# ---------------------------------------------------------------------------
# Training and test split (Section III.C.3)
# ---------------------------------------------------------------------------
TRAIN_FRACTION = 0.70               # share of DRIVERS in the training set
SPLIT_SEED = 42                     # seed of the driver shuffle (Section III.I)

# ---------------------------------------------------------------------------
# Performance stratification (Section III.D)
# ---------------------------------------------------------------------------
K_RANGE = range(2, 9)               # NOT USED with k fixed; no source for this range
# DECIDED (fas, 2026-12-03): k = 3, fixed to follow the three performance
# levels (fast, medium, slow) of Hojaji et al. (2026, Sec. 3.3). The Elbow and
# Silhouette curves are NOT computed (fas: no check, the study follows the
# baseline framework). The options "combined", "elbow" and "silhouette" remain
# in step2 but are not used, and K_RANGE has no source.
K_SELECTION = 3
# K-Means settings of Hojaji et al. (2024b, Sec. 3.1, scikit-learn): k-means++
# initialization, n_init = 2, max_iter = 1000, random state 42. Hojaji et al.
# (2026) cluster laps by the same approach.
KMEANS_SEED = 42
KMEANS_N_INIT = 2
KMEANS_MAX_ITER = 1000
KMEANS_INIT = "k-means++"

# ---------------------------------------------------------------------------
# Feature selection (Section III.E)
# ---------------------------------------------------------------------------
PEARSON_MIN_ABS_R = 0.1             # drop a KPI when |r| < 0.1 for BOTH targets
TOP_K = 10                          # K, parity with Hojaji et al. (2026)
MODEL_SEED = 42                     # seed of the XGBoost models (Section III.I)

# ---------------------------------------------------------------------------
# Surrogate model (Section III.F)
# ---------------------------------------------------------------------------
CV_FOLDS = 10                       # grouped by driver
PARAM_GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [200, 500, 1000],
    "subsample": [0.8, 1.0],
    "min_child_weight": [1, 5],
}

# ---------------------------------------------------------------------------
# Settings added after the first full run (2026-11-16), now in Chapter III
# (F.1, G.2, G.6). `python main.py --as-written` turns them off to reproduce
# the first run (optimized laps of 66 to 74 s, Section III.G.6).
# ---------------------------------------------------------------------------
# (1) How the surrogate model is trained on microsector time:
#   "relative" : on the time divided by the median time of that microsector in
#                the training rows; predictions are converted back to seconds
#   "absolute" : on the time in seconds (Chapter III as first written)
SURROGATE_TIME_TARGET = "relative"

# (2) Support guard, shared by both fitness functions (SupportGuard, step 5).
SUPPORT_GUARD = True                # False: no guard (as first written)
SUPPORT_INCLUDE_ENTRY_SPEED = True  # guard on (KPIs, entry speed); False: KPIs only
SUPPORT_PERCENTILE = 50             # tau_n = median NN distance (G.6); 75 and 95 in H.6
SUPPORT_MODE = "feasibility"        # Deb's (2000) feasibility rule (G.6); "penalty" is
SUPPORT_WEIGHT = 100.0              # the preliminary weighted test only (G.6), not used
FEASIBILITY_OFFSET = 1000.0         # any value larger than every lap time

# (3) Initial population of the GA:
#   "recorded_laps" : training laps drawn at random with replacement
#   "random"        : uniform random genes within the training ranges
#                     (Chapter III as first written)
GA_INITIALIZATION = "recorded_laps"

# ---------------------------------------------------------------------------
# Panel revisions (2026-11-28), now in Chapter III (G.6, H.5)
# ---------------------------------------------------------------------------
# (4) Lap closure constraint, part of the same feasibility rule as (2):
#     |v_exit,19 - v_entry,1| <= tau_c, where tau_c is this percentile of the
#     same gap over the Fast-cluster training laps. The excess is divided by
#     the training speed range of microsector 1 so that it is in the same
#     scaled units as S, and squared like S.
LAP_CLOSURE_CONSTRAINT = True
LAP_CLOSURE_PERCENTILE = 95

# (5) Uncertainty band: every best lap is also re-scored (chained) by the
#     surrogate models fitted on the training part of each of the CV_FOLDS
#     driver-grouped folds, with the tuned hyperparameters.
FOLD_UNCERTAINTY = True

# ---------------------------------------------------------------------------
# Genetic algorithm (Section III.G.1, Table 3.5; Hojaji et al., 2026)
# ---------------------------------------------------------------------------
GA_POPULATION = 120
GA_GENERATIONS = 200
GA_TOURNAMENT_SIZE = 3
GA_ELITES = 2
GA_CROSSOVER_PROB = 0.8             # two-point crossover
GA_MUTATION_SIGMA = 0.05            # Gaussian, on genes scaled to [0, 1]
GA_MUTATION_GENE_PROB = 0.15        # applied to each gene
# Section III.G.1 reads the 0.15 rate as per gene, so every offspring is
# passed to the mutation operator (individual-level probability 1.0) and each
# of its genes is then mutated with probability 0.15.
GA_MUTATION_INDIVIDUAL_PROB = 1.0
PENALTY_WEIGHT = 0.1                # lambda in Fitness = T + lambda * P

# ---------------------------------------------------------------------------
# Experimental comparison (Section III.H)
# ---------------------------------------------------------------------------
N_SEEDS = 30
FIRST_SEED = 1                      # seeds 1, 2, ..., 30 (Section III.I)
ALPHA = 0.05

# Number of parallel worker processes for the GA runs (-1 = all cores).
N_JOBS = -1
