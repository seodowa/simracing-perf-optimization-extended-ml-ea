"""
Step 5 - Genetic algorithm and fitness functions (Section III.G, Specific Objective 3).

    G.1  the GA of Hojaji et al. (2026), unchanged (Table 3.5), built with DEAP
    G.2  encoding: 19 x K genes, min-max scaled to [0, 1] on the training ranges
    G.3  coupled fitness function             (Equations 3.5 and 3.6)
    G.4  penalty term P, transitions only     (Equation 3.7)
    G.5  microsector-independent fitness function (Equation 3.8)
    G.6  physical feasibility constraints: support constraint S (Eq. 3.9)
         and lap closure C (Eq. 3.10), handled with Deb's (2000)
         feasibility rule

Both fitness functions call the SAME surrogate model (step4_surrogate.py) and
share the KPIs, the penalty term, lambda, the constraints, the initial
populations (recorded training laps, G.2) and the random seeds. The only
difference between them is how the entry speed of each microsector is set.
`python main.py --as-written` turns the constraints and the recorded-lap start
off to reproduce the first full run (Section III.G.6).
"""

import random

import numpy as np
from scipy.spatial.distance import cdist
from deap import base, creator, tools, algorithms

import config as cfg
from step1_preprocessing import to_lap_array
from step4_surrogate import rollout


# ---------------------------------------------------------------------------
# G.4  Penalty term (Equation 3.7)
# ---------------------------------------------------------------------------
def transition_penalty(genes, transition_median):
    """
    P = sum over n = 1..18 and k = 1..K of [ (g[n+1,k] - g[n,k]) - m[n,k] ]^2

    genes: (pop, 19, K) scaled gene values; transition_median: (18, K), the
    median of the same change over the Fast-cluster training laps.
    Returns P for every individual, shape (pop,).
    """
    change = genes[:, 1:, :] - genes[:, :-1, :]
    return ((change - transition_median) ** 2).sum(axis=(1, 2))


# ---------------------------------------------------------------------------
# G.6  Support constraint (Equation 3.9): keep the search where the surrogate has seen data
# ---------------------------------------------------------------------------
class SupportGuard:
    """
    Measures how far a candidate's input in each microsector lies from the
    inputs recorded in the training laps of that microsector.

    Each gene alone is always inside its training range, but a COMBINATION of
    KPI values can still be one that no lap contains. Tree models give
    unreliable predictions for such inputs. For microsector n, the guard takes
    the candidate's vector (the K scaled KPIs, plus the scaled entry speed when
    include_entry_speed is True), finds the nearest training row of the same
    microsector (Euclidean distance) and compares that distance d_n with a
    tolerance tau_n: the median (50th percentile) of the nearest-neighbour
    distances among the training rows themselves. The violation is

        S = sum over n = 1..19 of max(0, d_n - tau_n)^2

    S is zero when every microsector of the candidate is at least as close to
    a recorded microsector as a typical recorded microsector is to its own
    nearest neighbour. Entry speed is scaled like the genes: min-max over the
    training rows of that microsector.
    """

    def __init__(self, train_rows, scaler, include_entry_speed=None, percentile=None,
                 mode=None, weight=None):
        self.include_entry_speed = (cfg.SUPPORT_INCLUDE_ENTRY_SPEED
                                    if include_entry_speed is None else include_entry_speed)
        self.percentile = cfg.SUPPORT_PERCENTILE if percentile is None else percentile
        self.mode = cfg.SUPPORT_MODE if mode is None else mode
        self.weight = cfg.SUPPORT_WEIGHT if weight is None else weight
        percentile = self.percentile

        scaled = scaler.encode(to_lap_array(train_rows, scaler.kpis))       # (laps, 19, K)
        v_entry = to_lap_array(train_rows, ["v_entry"])[:, :, 0]            # (laps, 19)
        self.v_min = v_entry.min(axis=0)
        self.v_span = np.where(v_entry.max(axis=0) > self.v_min,
                               v_entry.max(axis=0) - self.v_min, 1.0)

        self.reference, self.tolerance = [], []
        for n in range(cfg.N_MICROSECTORS):
            vectors = scaled[:, n, :]
            if self.include_entry_speed:
                speed = (v_entry[:, n] - self.v_min[n]) / self.v_span[n]
                vectors = np.column_stack([vectors, speed])
            distances = cdist(vectors, vectors)
            np.fill_diagonal(distances, np.inf)
            self.reference.append(vectors)
            self.tolerance.append(np.percentile(distances.min(axis=1), percentile))
        self.tolerance = np.asarray(self.tolerance)

    def distances(self, genes, v_entry=None):
        """Nearest-neighbour distance of every individual in every microsector, (pop, 19)."""
        out = np.empty(genes.shape[:2])
        for n in range(cfg.N_MICROSECTORS):
            vectors = genes[:, n, :]
            if self.include_entry_speed:
                speed = (v_entry[:, n] - self.v_min[n]) / self.v_span[n]
                vectors = np.column_stack([vectors, speed])
            out[:, n] = cdist(vectors, self.reference[n]).min(axis=1)
        return out

    def violation(self, genes, v_entry=None):
        """S for every individual, shape (pop,)."""
        excess = np.maximum(0.0, self.distances(genes, v_entry) - self.tolerance)
        return (excess ** 2).sum(axis=1)


class LapClosure:
    """
    Lap closure constraint (Section III.G.6, Equation 3.10).

    The predicted exit speed of the last microsector must be within tau_c of
    the fixed entry speed of the first: |v_exit,19 - v_entry,1| <= tau_c.
    tau_c is the LAP_CLOSURE_PERCENTILE-th percentile of the same gap over the
    Fast-cluster training laps (recorded exit speed of microsector 19 minus
    recorded entry speed of microsector 1 of the same lap). The violation is

        C = ( max(0, |gap| - tau_c) / span_1 )^2

    where span_1 is the training range of entry speeds in microsector 1, so C
    is in the same scaled units as the support violation S.
    """

    def __init__(self, fast_train_rows, v_entry_1, percentile=None):
        self.percentile = cfg.LAP_CLOSURE_PERCENTILE if percentile is None else percentile
        v_entry = to_lap_array(fast_train_rows, ["v_entry"])[:, :, 0]
        v_exit = to_lap_array(fast_train_rows, ["v_exit"])[:, :, 0]
        self.recorded_gap = v_exit[:, -1] - v_entry[:, 0]
        self.tolerance = float(np.percentile(np.abs(self.recorded_gap), self.percentile))
        self.v_entry_1 = float(v_entry_1)
        self.span = 1.0

    def set_span(self, span):
        self.span = float(span)

    def gap(self, v_exit_last):
        return np.asarray(v_exit_last) - self.v_entry_1

    def violation(self, v_exit_last):
        excess = np.maximum(0.0, np.abs(self.gap(v_exit_last)) - self.tolerance)
        return (excess / self.span) ** 2


# ---------------------------------------------------------------------------
# G.3 and G.5  Fitness functions (minimized)
# ---------------------------------------------------------------------------
class _FitnessBase:
    """Parts shared by both fitness functions: decoding, P, lambda and the guard."""

    def __init__(self, surrogate, scaler, fast_ref, guard=None,
                 penalty_weight=cfg.PENALTY_WEIGHT, closure=None):
        self.surrogate = surrogate
        self.scaler = scaler
        self.fast_ref = fast_ref
        self.guard = guard
        self.penalty_weight = penalty_weight
        self.closure = closure

    def _combine(self, total, genes, v_entry, v_exit_last=None):
        """
        Fitness = T + lambda * P. When the guard is on, S is also computed and
        applied in one of two ways (guard.mode):
          "feasibility" : an individual with S > 0 is always worse than one
                          with S = 0, and individuals with S > 0 are ranked by
                          S alone (Deb's feasibility rule; no weight needed)
          "penalty"     : Fitness = T + lambda * P + guard.weight * S
        """
        penalty = transition_penalty(genes, self.fast_ref.transition_median)
        fitness = total + self.penalty_weight * penalty
        support = np.zeros_like(total)
        closure = np.zeros_like(total)
        if self.guard is not None:
            support = self.guard.violation(genes, v_entry)                 # S (Eq. 3.9)
            if self.closure is not None and v_exit_last is not None:
                closure = self.closure.violation(v_exit_last)              # C (Eq. 3.10)
            violation = support + closure                                  # S + C (G.6)
            if self.guard.mode == "feasibility":
                fitness = np.where(violation > 0, cfg.FEASIBILITY_OFFSET + violation, fitness)
            else:
                fitness = fitness + self.guard.weight * violation
        return fitness, total, penalty, support, closure


class CoupledFitness(_FitnessBase):
    """
    Coupled fitness function (Equations 3.5 and 3.6).

    The entry speed of microsector 1 is fixed at the mean entry speed of the
    Fast-cluster training laps. The surrogate model is then called one
    microsector at a time and each predicted exit speed becomes the next
    microsector's entry speed.

        Fitness_coup = T_coup + lambda * P
    """

    name = "coupled"

    def lap_time(self, genes):
        """T_coup for every individual; also the predicted times and exit speeds."""
        values = self.scaler.decode(genes)
        dt, v_exit, total = rollout(self.surrogate, values, self.fast_ref.v_entry_1)
        return total, dt, v_exit

    def entry_speeds(self, v_exit):
        """Chained entry speeds: the fixed start, then each predicted exit speed."""
        first = np.full((v_exit.shape[0], 1), self.fast_ref.v_entry_1)
        return np.hstack([first, v_exit[:, :-1]])

    def __call__(self, genes):
        """genes: (pop, 19, K). Returns (fitness, T, P, S, C), each of shape (pop,)."""
        total, _, v_exit = self.lap_time(genes)
        return self._combine(total, genes, self.entry_speeds(v_exit), v_exit[:, -1])


class IndependentFitness(_FitnessBase):
    """
    Microsector-independent fitness function (Equation 3.8).

    Every microsector's entry speed is fixed at the mean entry speed of the
    Fast-cluster training laps in that microsector. Predicted exit speeds are
    not used, so each microsector is scored on its own.

        Fitness_ind = T_ind + lambda * P
    """

    name = "independent"

    def lap_time(self, genes):
        """T_ind for every individual (all microsectors in one batch)."""
        values = self.scaler.decode(genes)                  # (pop, 19, K)
        pop, n, k = values.shape
        x = np.empty((pop, n, k + 2))
        x[:, :, :k] = values
        x[:, :, k] = self.fast_ref.v_entry_mean             # fixed entry speeds
        x[:, :, k + 1] = np.arange(1, n + 1)
        out = self.surrogate.predict_matrix(x.reshape(pop * n, k + 2))
        dt = out[:, 0].reshape(pop, n)
        self._last_v_exit = out[:, 1].reshape(pop, n)
        return dt.sum(axis=1), dt

    def __call__(self, genes):
        total, _ = self.lap_time(genes)
        v_entry = np.broadcast_to(self.fast_ref.v_entry_mean, genes.shape[:2])
        # Lap closure under the variant's own (unchained) prediction of the
        # last microsector's exit speed, so both variants face the same rule.
        return self._combine(total, genes, v_entry, self._last_v_exit[:, -1])


# ---------------------------------------------------------------------------
# G.1 and G.2  The GA (DEAP)
# ---------------------------------------------------------------------------
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)


def _clip_and_mask(individual, active_mask):
    """Clip genes to [0, 1]; genes with no training range stay at 0."""
    for i, active in enumerate(active_mask):
        if not active:
            individual[i] = 0.0
        elif individual[i] < 0.0:
            individual[i] = 0.0
        elif individual[i] > 1.0:
            individual[i] = 1.0


def _evaluate_batch(individuals, fitness_function, shape):
    """Evaluate many individuals at once (much faster than one by one)."""
    if not individuals:
        return
    genes = np.asarray(individuals, dtype=float).reshape((len(individuals),) + shape)
    fitness = fitness_function(genes)[0]
    for individual, value in zip(individuals, fitness):
        individual.fitness.values = (float(value),)


def run_ga(fitness_function, scaler, seed, population_size=cfg.GA_POPULATION,
           generations=cfg.GA_GENERATIONS, initial_pool=None):
    """
    One GA run with Hojaji et al.'s (2026) settings:

      population 120, 200 generations, tournament selection (size 3),
      elitism (the two best individuals are copied into the next generation),
      two-point crossover with probability 0.8, Gaussian mutation (sigma 0.05)
      applied to each gene with probability 0.15, mutated genes clipped to [0, 1].

    The seed fixes the initial population and every random operator, so two
    runs with the same seed start from the same population.

    Initial population: uniform random genes in [0, 1] (Chapter III, G.2), or,
    when initial_pool is given (scaled genes of recorded training laps, shape
    (laps, 19, K)), laps drawn at random with replacement from that pool.

    Returns a dict with the best individual (genes, shape (19, K)) and the best
    fitness of every generation.
    """
    random.seed(seed)
    np.random.seed(seed)

    shape = scaler.minimum.shape                          # (19, K)
    active_mask = scaler.active.ravel().tolist()
    n_genes = scaler.n_genes

    toolbox = base.Toolbox()
    toolbox.register("gene", random.random)               # uniform in [0, 1]
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.gene, n=n_genes)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0.0,
                     sigma=cfg.GA_MUTATION_SIGMA, indpb=cfg.GA_MUTATION_GENE_PROB)
    toolbox.register("select", tools.selTournament, tournsize=cfg.GA_TOURNAMENT_SIZE)

    if initial_pool is None:
        population = toolbox.population(n=population_size)
    else:
        population = [creator.Individual(
            initial_pool[random.randrange(len(initial_pool))].ravel().tolist())
            for _ in range(population_size)]
    for individual in population:
        _clip_and_mask(individual, active_mask)
    _evaluate_batch(population, fitness_function, shape)

    history = [min(ind.fitness.values[0] for ind in population)]
    for _ in range(generations):
        elites = [toolbox.clone(ind) for ind in tools.selBest(population, cfg.GA_ELITES)]
        parents = toolbox.select(population, population_size - cfg.GA_ELITES)
        # varAnd clones the parents, applies two-point crossover to consecutive
        # pairs with probability 0.8, then sends every offspring to the
        # per-gene Gaussian mutation (individual-level probability 1.0).
        offspring = algorithms.varAnd(parents, toolbox, cxpb=cfg.GA_CROSSOVER_PROB,
                                      mutpb=cfg.GA_MUTATION_INDIVIDUAL_PROB)
        for individual in offspring:
            if not individual.fitness.valid:
                _clip_and_mask(individual, active_mask)
        _evaluate_batch([ind for ind in offspring if not ind.fitness.valid],
                        fitness_function, shape)
        population = elites + offspring
        history.append(min(ind.fitness.values[0] for ind in population))

    best = tools.selBest(population, 1)[0]
    return {"genes": np.asarray(best, dtype=float).reshape(shape),
            "fitness": best.fitness.values[0],
            "history": np.asarray(history)}


# ---------------------------------------------------------------------------
# One run, re-scored (used by step6 for all 60 runs)
# ---------------------------------------------------------------------------
def run_and_rescore(variant, seed, surrogate, scaler, fast_ref, generations,
                    guard=None, initial_pool=None, closure=None):
    """
    Run one variant with one seed, then re-score its best lap with the chained
    surrogate model (Equations 3.5 and 3.6 without the penalty), which is the
    common judge for both variants (Section III.H.2).
    """
    coupled = CoupledFitness(surrogate, scaler, fast_ref, guard, closure=closure)
    fitness_function = coupled if variant == "coupled" else IndependentFitness(
        surrogate, scaler, fast_ref, guard, closure=closure)

    result = run_ga(fitness_function, scaler, seed, generations=generations,
                    initial_pool=initial_pool)
    genes = result["genes"][None, :, :]

    own_fitness, own_time, penalty, support, closure_violation = fitness_function(genes)
    chained_time, chained_dt, v_exit = coupled.lap_time(genes)
    chained_support = (guard.violation(genes, coupled.entry_speeds(v_exit))[0]
                       if guard is not None else 0.0)
    chained_closure = (closure.violation(v_exit[:, -1])[0]
                       if guard is not None and closure is not None else 0.0)

    return {
        "variant": variant,
        "seed": seed,
        "best_fitness": float(own_fitness[0]),
        "own_lap_time": float(own_time[0]),          # T_coup or T_ind
        "penalty": float(penalty[0]),
        "support_violation": float(support[0]),      # S (Eq. 3.9) under the run's own fitness
        "closure_violation": float(closure_violation[0]),  # C (Eq. 3.10) under the run's own fitness
        "chained_lap_time": float(chained_time[0]),  # re-scored by the chained judge
        # S when the lap is driven through the chain (equals support_violation
        # for coupled runs; for independent runs it shows whether the lap is
        # still close to recorded data once its real entry speeds are used).
        "chained_support_violation": float(chained_support),
        # C when the lap is driven through the chain (H.2).
        "chained_closure_violation": float(chained_closure),
        # Overstatement gap (independent runs): own prediction minus chained lap time.
        "overstatement_gap": float(own_time[0] - chained_time[0]),
        # Lap closure gap (G.6, H.2): last chained exit speed minus the fixed entry speed.
        "lap_closure_gap_kmh": float(v_exit[0, -1] - fast_ref.v_entry_1),
        "lap_closure_within_tolerance": (bool(abs(v_exit[0, -1] - fast_ref.v_entry_1)
                                              <= closure.tolerance)
                                         if closure is not None else None),
        # Chained predictions of the best lap, microsector by microsector.
        "chained_dt": chained_dt[0],
        "chained_v_exit": v_exit[0],
        "genes": result["genes"],
        "targets": scaler.decode(result["genes"]),   # original units, (19, K)
        "history": result["history"],
    }
