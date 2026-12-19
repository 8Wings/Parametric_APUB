# Parametric APUB for Decision Making under Parameter Uncertainty

Research code for the ICLR 2027 paper. This repository reproduces the **PB-APUB and WLB-APUB portions** of Figures 1-2 and Tables 1-6. It contains only these two methods, their shared fitting and optimization routines, synthetic data generators and reporting code.

PB simulates training sets from the fitted mixture and refits each one. WLB refits the original observations with randomized likelihood weights. Both methods optimize the average of the upper bootstrap percentiles of fitted expected cost. At level zero they average all fits.

## Setup

Tested with Python 3.13.9. From the repository root in a new environment, run

```sh
python -m pip install -r requirements.txt
python run_all.py --smoke --workers 2
```

The smoke test generates inputs and runs both methods for both families using replication 1, N=100, level 0.5 and 20 draws. It writes to `runs/smoke/` and does not enter the reported experiment.

## Reproduce the study

```sh
python run_all.py --workers 4
```

This command generates the synthetic data, fits the models, solves the optimization problems and produces the reports. No downloads or saved results are needed after dependency installation. The full run is computationally intensive.

To generate inputs only, use `python run_all.py --generate-only`. The full command can then reuse those files.
The fixed seeds are 20260910 for normal and 20260911 for lognormal demand. For replication i, the generator initializes NumPy with SeedSequence([seed, 1, i]) and draws 1000 demand vectors. The smaller datasets are prefixes of the same sample. See `design.py`, `apubexp/population.py` and `apubexp/models/`. Floating-point differences between linear algebra libraries may affect simulated observations, local mixture fits and final results. Exact numerical identity across platforms is not guaranteed.

The full study uses two fixed three-component mixture populations, 20 products, 30 training replications, sample sizes 100, 200 and 1000, and nine levels from 0 to 0.8. The adaptive bootstrap grows in increments of 500 up to 10000 draws. The training data and population parameters are generated under `runs/paper/<family>/inputs/`. Population parameters are used for evaluation. Fitting uses training observations only.

Run one family or a subset with e.g.
```sh
python run_all.py --family normal --methods pb wlb --instances 1 2 --N 100 --levels 0.5 --workers 4
```

Repeat the command to resume. Keep source files, dependencies, inputs and the run directory unchanged. Use a new directory with `--run runs/new` after changing code or settings. Avoid simultaneous writers to one run. Smoke results are separate.

Partial results appear in `runs/paper/<family>/results.csv` and `summary.csv`. Once all 1620 decisions for a family are complete, the program generates that family's displays from the fresh results in `runs/paper/outputs/`. Each family produces a PDF and PNG figure, a CSV summary and a LaTeX file with three tables (requires longtable and booktabs). Blue shows mean regret and the 20th to 80th percentile band. Red shows the fraction of replications in which the reported bound covers true expected cost at the recommended decision.

## Repository guide

- `methods/` implements the two resampling procedures.
- `bootstrap_engine.py` manages adaptive sampling and checkpoints.
- `solver.py` and `apubexp/` implement fitting, expected costs, optimization and storage.
- `report.py` and `displays.py` compute summaries and generate plots and tables.
- `configs/` contains the two study configurations.

Generated runs are excluded from version control. Install dependencies separately using the pinned requirements.
