# Documentation

[Project overview and quick start](../README.md)

| Guide | Contents |
| --- | --- |
| [Getting started and API](getting-started.md) | Installation, offline demo, `.env`, Ember transport, Python API, tests |
| [Local viewer](viewer.md) | Saved samples, controls, telemetry, live search, demo preparation |
| [Search architecture](architecture.md) | Bayesian beliefs, lookahead, UCB baseline, budgets, coordinates |
| [Calibration](calibration.md) | Separate images, collection, smoothed likelihoods, profile validation |
| [Datasets](datasets.md) | V*Bench/DOTA preparation, provenance, annotations, source terms |
| [Benchmarking](benchmarking.md) | Synthetic tests, real-image evaluation, six-method suite, stopping protocols |
| [Results and figures](results.md) | JSONL inputs, offline charts, all eight images, accounting and limitations |
| [Performance](performance.md) | Local crop/encoding/planning optimizations and profiling |

Commands assume the repository root as the working directory. `.env`, datasets,
calibration observations, and full run artifacts are excluded from Git. A fresh
clone can run the offline synthetic demo immediately after installation; real
image demonstrations require local data and matching saved runs.
