# Calibration

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

Calibration infrastructure is available without API credentials. Preparing the default
`artifacts/calibration/mixed40/` collection creates **20 V*Bench natural images
and 20 DOTA training images**, disjoint from all 50 evaluation images by source
identity, ID, and actual image SHA-256. Original source sets remain in `vstar20/`
and `dota20/`; the combined collection copies their original bytes into an
independent asset directory. Preparation and fitting recheck separation.

The 632 planned crops include 240 full-target views, 316 non-overlapping negatives,
and 76 partial views. Partial views are retained for diagnostics and excluded
from fitting. Overview negatives are explicitly recorded downsampled crops,
not invented absent-class annotations. These counts describe the prepared crop plan. Collected observations and fitted
profiles are local artifacts, not files bundled with a fresh clone.
```bash
uv run python -m vision.calibration prepare
uv run python -m vision.calibration plan
# Collection preview only; makes no model calls.
uv run python -m vision.calibration collect
```

Once credentials are available, collection is explicit:

```bash
uv run python -m vision.calibration collect --run
uv run python -m vision.calibration fit --observations artifacts/calibration/mixed40/ember/observations.jsonl --output artifacts/calibration/mixed40/ember/profile.json --alpha 0.5
uv run python -m vision.replay --calibration-profile artifacts/calibration/mixed40/ember/profile.json
```

Likelihood estimates use Dirichlet smoothing `(count + alpha)/(n + 3*alpha)`.
For the three categorical outcomes, `alpha=0.5` gives the Jeffreys prior
`Dirichlet(1/2, 1/2, 1/2)`. Estimates are computed
for positive/uncertain/negative outcomes, separately for inside/outside and
proposal/verification/overview stages. Supported depth buckets are used first,
then pooled same-stage estimates. Missing stages retain explicitly marked
heuristics. Verification also estimates bbox localization correctness with Beta
smoothing, so a positive report inside a crop is not assumed to localize correctly.
Model, provider, prompt version, thresholds, and available generation/endpoint
identity are checked before applying a profile. Mock/custom fits remain diagnostic
and cannot be loaded as Ember calibration. “Learned” means fitted response
frequencies, not a guarantee of calibrated accuracy in a new domain.

The pilot covers both natural and aerial imagery; this does not guarantee
adequate calibration for every class or resolution. Negative labels are
annotation-derived, and unannotated similar objects remain a labeling limitation.
The 50 evaluation cases stay held out.
A fresh clone must collect or obtain matching observations and fit a profile;
the local demonstration’s fitted profile is excluded from Git.

## Source preparation and band analysis

Both preparation commands default to the 40-image mixed collection. Use
`prepare --source vstar` or `prepare --source dota` to prepare one source;
`--count` is the per-source count. DOTA calibration uses original training
images with unique, nondifficult, sub-percent targets. Valid cached assets
are verified before reuse. Source terms apply to calibration images too.

[`scripts/analyze_calibration_bands.py`](../scripts/analyze_calibration_bands.py)
compares score-band choices using grouped calibration data. Inspect its
`--help` before use; policy and band selection must remain separate from the
held-out evaluation. Reasoning levels and profile identities must match the
search being evaluated.
