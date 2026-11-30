# Syncytia model

Fits a five-compartment Erlang two-step fusion model to digitized curves. The
current implementation is `syncytia-model.py`; earlier model variants remain in
Git history.

## Reproduce locally

Use Python 3.14 and install the pinned environment with
`python -m pip install -r requirements.txt`. Then run:

```sh
python -m unittest discover -s tests -v
MPLBACKEND=Agg python syncytia-model.py --data 'Fig.csvs/*.csv'
```

The second command writes panel PNGs to the current directory. Raw CSVs remain
unchanged. Both headered and headerless files retain every numeric observation;
malformed or nonfinite observations fail with their source line. Preprocessing
sorts times, subtracts the first value, and normalizes to the observed range by
default. The initial model state is at the first retained observation time, not
necessarily the experimental time zero. Fitting now retains the formerly dropped
first row of headerless CSVs, so previous fitted metrics and plots must be rerun.

## Numerical checks and limitations

Tests cover all headerless source files, invalid inputs, preservation of raw
arrays, the analytic living-mass identity `M(t)=M(0) exp(-delta t)`, absence of
signal without fusion, and convergence under tighter ODE tolerances. Failed ODE
integrations and undefined observables are rejected. These are computational
checks, not validation against new experimental measurements.

The states are donors D, acceptors A, fusion intermediates F1/F2, and syncytia S.
The observable is `S/(D+A+F1+F2)`; it can exceed one and is not a bounded cell
fraction. All living compartments share one death rate. Fusion terms conserve
living mass; death removes it. Digitization uncertainty, sampling dependence,
parameter identifiability and agreement of the observable with a physical cell
index remain unvalidated. Normalizing each curve changes its noise structure.
The printed `chi^2` uses residual-estimated variance and is not an independent
goodness-of-fit test or a calibrated p-value. AIC values are exploratory and
should not support causal or clinical claims.
