# Local viewer and saved demonstrations

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

## Start the viewer

```bash
uv run python run_demo.py --mock
uv run python -m vision.replay
```

Open <http://127.0.0.1:8765>. The server binds to loopback and serves only its
allowlisted viewer, image, and search endpoints. Stop it with Ctrl+C.
The mock demo writes its original source image and trajectory to `artifacts/demo/`.
No key or downloaded dataset is needed for this path.

To open another saved run:

```bash
uv run python -m vision.replay --run /path/to/result.json --image /path/to/source.png --port 8766
```

The source dimensions must match the saved `image_size`. Saved observations
make no new model requests. Real-image datasets, calibration profiles, and
recorded runs are local, Git-ignored artifacts; they are not shipped in a fresh clone.

## Controls and telemetry

The sample picker shows descriptive names. **Run** loads a saved sample and
starts playback automatically with camera-follow enabled. **Previous** or the
left arrow goes back one inspection; **Play/Pause** or Space resumes or pauses.
Playback uses recorded request durations where available, with a fallback delay
for older runs. There is no forward scrubber or speed selector.

The image canvas supports pan/zoom, the current crop and model response,
**Predicted target**, **Follow camera**, and a separate **Ground truth** toggle.
Reference truth never changes the displayed search trajectory or Bayesian update.
Predicted boxes are translated into source-image pixels and remain separate from
reference boxes; moving backward does not reveal future predictions.

Bayesian runs show a smoothly shifting probability field, regional totals,
absent probability, and a separate image overlay. Smoothing is visual; labeled
region totals are authoritative. The calibration label comes from the recorded
observation-model metadata. Without a learned profile, heuristic likelihoods
are identified as such.

UCB runs instead show the quadtree, visit counts, rewards, and selected path.
All four children appear on expansion, including unvisited siblings. Older
trajectories reconstruct the visible prefix without exposing future observations.

Telemetry shows attempted calls, confidence, and cost when available. Enriched
saved runs include cumulative input/output tokens and estimated original API
cost; the saved pricing date/source is retained. Cached input is part of input,
and reasoning is part of output. Moving backward also rewinds these counters.
Live costs remain unknown unless a per-attempt estimate is supplied. Neither
estimate is an invoice. There is no synthetic 16-call-grid savings card.

Cytoscape is pinned and locally vendored with its MIT license. The viewer has
no CDN dependency or frontend build step.

## Start a live search

Open **New search**, choose an image or loaded dataset example, enter a target
query, choose a budget and policy, and press **Start search**. Completed
inspections stream into the image, crop, belief field, and counters.

- **Mock** stays offline and detects magenta pixels; it ignores query semantics.
- **Ember** requires the server to start with `META_MODEL_API_KEY` available.
  It sends the query and image crops to Meta. The browser never receives the key.
- The budget includes failed requests and retries. Errors preserve completed
  observations; no live failure silently becomes a mock result.

The UI accepts uploads up to 80 MiB and the server limits decoded images to
40 million pixels. EXIF orientation is applied. The form accepts budgets 1–100
and defaults to maximum depth 2. One live search runs at a time. Uploads and
live results are held in memory, not persisted across server restarts.

Load a matching profile for calibrated live Bayesian search:

```bash
uv run python -m vision.replay --calibration-profile artifacts/calibration/mixed40/ember/profile.json
```

See [calibration](calibration.md) to prepare, collect, and fit that profile.
Restart the server after changing `.env` or frontend files.

## Stopping and callbacks

Website searches and the CLI demo stop on positive verification with confidence
at least 0.95. High proposal scores, confident negatives, and weaker positive
reports do not trigger that condition. `stop_reason` records verification,
budget exhaustion, or exhaustion of distinct search actions as applicable.

For UCB experiments, `run_demo.py --policy ucb --exhaust-budget` continues after
detection. Library callers control `stop_on_detection` and `detection_threshold`;
Bayesian positive verification remains terminal. Saved demonstrations retain
their recorded stopping protocol, including evaluator-stopped first-hit runs.

`VisionSearchEngine(..., on_inspection=callback)` calls the callback after each
completed inspection, before the next query. Exceptions stop the search; the
callback itself does not add requests.

## Prepare the five saved demonstrations

After the matching 50-image first-hit results and dataset exist locally:

```bash
uv run python scripts/prepare_demo_samples.py
uv run python -m vision.replay --dataset-manifest artifacts/datasets/vision50/manifest.json --evaluation-dir artifacts/evaluation/vision50
```

The exporter reads `artifacts/comparison/vision_first_hit/results.json`, its
`run.json` calibration metadata, and recorded trajectories. It validates image
identity, successful localization, attempt counts, usage, and query alignment,
then writes five viewer-ready replays under `artifacts/evaluation/vision50/`:
slippers, mountain-village bus, satellite plane, handbag, and baseball diamond.
This script makes no model calls. Its files must be regenerated if the source
measurements change; it is not a generic dataset evaluator.

The catalog checks completion and manifest/run fingerprints before enabling
saved measured examples. Without matching results it displays unrun candidates
instead. Selecting successful demos does not change the all-case benchmark
summary. See [datasets](datasets.md) and [benchmarking](benchmarking.md) for the
preparation and evaluation steps.
