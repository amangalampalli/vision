# Local processing performance

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

Cropping uses Pillow's native implementation at the original pixel resolution.
The Bayesian planner represents each quadtree region as a contiguous range of
leaf cells, avoiding a dense mask per region. Two-step lookahead calculates
expected continuation values from region and intersection masses; actual
observations still update the full posterior. Planning caches last only for a
single decision so they cannot reuse stale beliefs. Near-tied finalists use the
original numerical calculation to preserve branch selection under roundoff.

Provider image transport uses lossless PNG compression level 3 across Vision,
Ember agents, and the initial Codex image. Set `png_compress_level=6` on
`EmberClient` or `EmberAgentClient` to restore Pillow's default compression.
Sampled VStar and DOTA quadrant encodes took 41.6→20.9 ms and 302.4→188.1 ms,
respectively, with 7.7% and 3.2% larger payloads. Upload bandwidth can change
that tradeoff. The localhost viewer uses level 1 and initializes its search
engine only once. Its deliberate mock animation delay is unchanged.

`scripts/profile_local_pipeline.py` compares local processing against the source
snapshots retained in `artifacts/performance/before/` and writes timings to
`artifacts/performance/local_pipeline.json`. It uses fixed fake responses and
real encoders, never model requests. The snapshots and measurements are local,
Git-ignored artifacts; they must be retained to rerun this before/after check:

```bash
uv run python scripts/profile_local_pipeline.py --repeats 5
```

Five warm repetitions of a 12-call search with fixed fake responses measured:

| Local processing fixture | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| VStar `sa_10033.jpg` | 533 ms | 309 ms | 1.72× |
| DOTA `P0019.png` | 2,706 ms | 1,685 ms | 1.61× |
| Seeded 4096×4096 noise | 2,201 ms | 1,958 ms | 1.12× |

Each comparison checks the selected action sequence against the archived
implementation. Pass `--image PATH --output PATH` to profile another local image;
`--memory` optionally adds allocation measurements. These examples measure
search initialization, planning, crops, and request preparation, excluding
provider and network time. They do not measure success on the pictured targets.

Alternative libpng/libspng encoders were also measured with conversion and
base64 costs included. At similar payload sizes the gain was only 9–13%; the
fastest alternative enlarged a real DOTA crop by 43%. Pillow remains the runtime
dependency. The optional comparison can be reproduced without changing project
dependencies using `uv run --with imagecodecs python scripts/profile_image_encoders.py`.

These are local overhead measurements, not estimates of live inference latency
or benchmark accuracy. Calibration and the evaluation cases are unchanged.

The archived before/after fixtures referenced above are not included in a fresh clone.
For tests that do ship with the repository, see [validation](getting-started.md#tests-and-packaging).
