# Vision

**Bayesian spatial search for tiny targets in high-resolution images.**

Vision chooses where a multimodal model should look next. It extracts native
pixel crops, interprets model scores through an observation model, updates a
spatial probability map, and uses two-step lookahead to choose the next
inspection. Meta Muse Ember supplies the visual assessments; UCB remains an
optional baseline.

The package includes a local viewer, a deterministic offline mock, calibration
tools, and reproducible comparison runners. Python **3.12+** is required.

## Quick start

```bash
uv sync
uv run python run_demo.py --mock
uv run python -m vision.replay
```

Open **http://127.0.0.1:8765**. The mock creates a synthetic high-resolution image,
finds a magenta target, and saves a run for the viewer. `--mock` guarantees no API
calls, even when a key is configured. It tests the pipeline, not real-world
recognition accuracy.

Without `uv`, install the package into a Python 3.12+ environment with
`python -m pip install -e .`, then run the same Python entry points.

## Use Ember

Create a project-root `.env` containing `META_MODEL_API_KEY=your_key`. It is
ignored by Git. Restart the process after changing it, then run:

```bash
uv run python run_demo.py --image scene.png --query "a small cracked solder joint" --budget 15
```

Live requests send image crops and the query to Meta and may incur charges.
To use learned likelihoods, supply a matching `--calibration-profile`; without
one, Bayesian search uses explicit heuristic likelihoods. See
[setup and API](docs/getting-started.md) and [calibration](docs/calibration.md).

## How it works

**Native crop → Ember assessment → calibrated likelihood → spatial belief → next crop**

The planner balances inspecting promising regions with observations that make a
useful follow-up possible. Verification returns a bounding box in source-image
coordinates. The viewer exposes crops, probability shifts, model responses,
attempt counts, and available usage/cost telemetry.

## Documentation

| Guide | What you need |
| --- | --- |
| [Getting started and API](docs/getting-started.md) | Installation, configuration, library examples, tests |
| [Viewer](docs/viewer.md) | Run saved demos or stream a new search |
| [Architecture](docs/architecture.md) | Bayesian search, lookahead, UCB, budgets and boxes |
| [Calibration](docs/calibration.md) | Fit likelihoods on separate images |
| [Datasets](docs/datasets.md) | Prepare the 25 V*Bench + 25 DOTA subset |
| [Benchmarking](docs/benchmarking.md) | Collect and resume model comparisons |
| [Results and figures](docs/results.md) | All eight exported graphs, JSONL inputs and interpretation |
| [Performance](docs/performance.md) | Local processing optimizations and profiling |

The graphs are included in `assets/`. Source datasets, calibration profiles, and
full run logs are local artifacts and are **not included in a fresh clone**.
The [results guide](docs/results.md) explains the exported figures’ scoring,
stopping, timing, and data-consistency limitations.

## Development

```bash
uv run python -m unittest discover -s tests -v
node --test tests/test_dashboard.cjs
uv build
```

The Python package is `vision`, the distribution is `vision-search`, and the
public engine is `VisionSearchEngine`. The viewer runs directly from Python;
there is no frontend build step.
