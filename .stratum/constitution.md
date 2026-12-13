# Simracing Performance Optimization Constitution

## Core Principles

### I. Thesis Fidelity

- The pipeline MUST implement Chapter III ("III. Methodology") as written. Results MUST match
  the thesis.
- `coach.py`, `step5_ga_fitness.py` and `step6_comparison.py` are thesis code. They MUST NOT
  change without the user's explicit OK for that change.

Rationale: the thesis reports results from this code. A silent change breaks the link between the
paper and the code.

## Governance

- This constitution overrides tool defaults and other practices for this repo.
- Amend it with `/stratum:st-constitution`. Each amendment bumps the version: MAJOR for a removed
  or redefined principle, MINOR for a new principle or section, PATCH for wording.
- Every spec, plan and review MUST check the change against these principles.

**Version**: 1.0.0 | **Ratified**: 2026-12-13 | **Last Amended**: 2026-12-13
