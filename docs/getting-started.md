# Getting started and API

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

## Installation and offline demo

```bash
uv sync
uv run python run_demo.py --mock
```

Or, using a Python 3.12+ virtual environment:

```bash
python -m pip install -e .
python run_demo.py --mock
```

The demo generates a seeded 4096×4096 textured image with a 16×16 magenta glyph,
prints the selected policy’s inspections and running candidates,
and writes `artifacts/demo/result.json`, `ground_truth.json`, `preview.png`,
and the native `best_patch.png`. It uses the mock automatically when
`META_MODEL_API_KEY` is absent. `--mock` forces offline execution even with a key.

The demo defaults to depth two so a short budget can exercise verification;
the library defaults to depth four. Deeper search trades additional calls for
smaller patches and can exhaust its budget with only an unverified proposal.

```bash
uv run python run_demo.py --mock --budget 30 --max-depth 4 --seed 7
uv run python run_demo.py --image scene.png --query "a small cracked solder joint" --budget 15
```

The mock detects saturated magenta pixels, ignores query semantics, and never
receives ground-truth coordinates. Its synthetic results test the pipeline;
they are not estimates of Ember performance on arbitrary images.

## Live Ember configuration

Ember requests use Meta's automatic prefix caching, with stable optional
`prompt_cache_key` routing hints: `vision-patch-v1` for Vision/calibration and
`vision-ember-agent-v1` for crop-tool agents. Agent turns retain the identical
conversation prefix so earlier image/context input can be reused by the provider.
Prompts, native pixels, and reasoning settings are unchanged. Routing hints do
not guarantee cache hits; no padding or extra cache-warming requests are sent.

Both clients accept `prompt_cache_key="your-stable-key"`; passing `None` omits
the routing hint, while Meta's automatic caching still applies. Actual cached
input tokens and routing policy are saved in usage/metrics. Cached input is a
subset of total input, not an additional token charge. The existing calibration
and benchmark checkpoints skip completed work on an unchanged resume, and plots
reuse saved JSONL. Fresh measurements never substitute an old model answer or
record a replay as a new fast inference. Completed Codex JSONL remains usable for
offline merging; code-fingerprint guards still prevent incompatible execution
resumes after implementation changes.

See [Meta's caching documentation](https://dev.meta.ai/docs/prompt-caching).
Caching reduces potential cost but does not enforce a campaign dollar limit;
a campaign ceiling must be enforced separately through provider limits or a spending guard.

Put your key in the project-root `.env` file as `META_MODEL_API_KEY=your_key`,
then restart the Python command or viewer server and run without `--mock`.
`python-dotenv` loads this file automatically at package startup; exported
environment variables take precedence. The file is ignored by Git and is not
packaged. With a separately installed wheel, `.env` is read from the current
working directory. Set `PYTHON_DOTENV_DISABLED=1` to disable loading. The default endpoint is
`https://api.meta.ai/v1/chat/completions`, using bearer authentication and the
documented model ID `muse-ember-1.0` (`ember` is accepted as a local alias).
Override with `META_MODEL_API_ENDPOINT` and `META_MODEL_NAME` when needed.

The client sends a lossless PNG data URL, explicitly requests high-detail image
processing and integer crop-relative pixel coordinates, and requests strict
JSON schemas. Pydantic checks probabilities, types, positive box areas, and
bounds. Transport failures, transient statuses and invalid responses have
bounded retries; permanent 4xx and redirects fail immediately. No model output
or API key is included in error messages. A failed live call never silently
falls back to mock data.

The wrapper follows Meta's [Muse Ember docs](https://dev.meta.ai/docs/muse-ember),
[media understanding guide](https://dev.meta.ai/docs/media-understanding),
[structured output guide](https://dev.meta.ai/docs/structured-output),
[Chat Completions schema](https://dev.meta.ai/docs/api-reference/chat-completions/schemas),
and [error handling guide](https://dev.meta.ai/docs/error-handling).
Automated transport tests use fake responses; a passing test suite does not
validate current provider behavior or pricing. Native PNG transport preserves input pixels,
but cannot guarantee the provider avoids internal resizing or preprocessing.

## Python API

```python
from PIL import Image
from vision import VisionSearchEngine, MockClient

with Image.open("scene.png") as source:
    image = source.convert("RGB")

engine = VisionSearchEngine(
    image=image,
    query="a tiny bright magenta micro-glyph",
    budget=15,
    max_depth=4,
    policy="bayesian",
    c_param=1.414,  # Used by the UCB baseline.
    epsilon=0.05,
    min_crop_size=64,
    seed=7,
    client=MockClient(),  # Omit to choose Ember when its API key is set.
    verbose=True,
)
result = engine.run()
print(result.best_bbox, result.total_calls)
if result.target_detected:
    print("Verified box:", result.verified_bbox)
```

All boxes are half-open `(x_min, y_min, x_max, y_max)` absolute pixel
coordinates unless explicitly named `bbox_within_crop`. The model's crop-relative
box is translated into the original image coordinate frame after verification.

| Module | Responsibility |
| --- | --- |
| `vision.quadtree` | `VisualNode`, `VisualTree`, idempotent TL/TR/BL/BR subdivision, exact pixel crops |
| `vision.bayesian` | Spatial posterior, calibrated observation likelihoods, two-step planning |
| `vision.bandit` | `HierarchicalUCB` / `UCTBandit`, epsilon exploration, ancestor reward updates |
| `vision.client` | `EmberClient`, `MockClient`, `PatchClient`, validated macro/micro schemas |
| `vision.core` | `VisionSearchEngine`, `SearchResult`, per-inspection telemetry |
| `vision.benchmark` | Synthetic fixtures, baselines, IoU, presence/retrieval metrics, JSON/CSV export |
| `vision.charts` | Illustrative and measured scaling plots |

## Tests and packaging

```bash
uv run python -m unittest discover -s tests -v
node --test tests/test_dashboard.cjs
uv build
```

Python tests cover crops, search policies, budgets, calibration, transport, metrics, and the local server. Node runs the dashboard tests; no frontend build step is required. See [architecture](architecture.md) for search semantics and [calibration](calibration.md) for learned profiles.
