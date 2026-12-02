# Results, JSONL logs, and figures

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root. Plotting reads saved measurements;
it does not start model inference.

## What is included

The repository includes eight exported comparison PNGs and their summary JSON
files under `assets/`. Full measurement logs, checkpoints, source images, and
calibration profiles live under Git-ignored `artifacts/` and must be supplied or
regenerated before rebuilding the figures.

## Comparison figures

### Vision and Ember agents

| Metric | Full-resolution image |
| --- | --- |
| Localization | [success.png](../assets/vision_vs_ember/success.png) |
| Input/output tokens | [tokens.png](../assets/vision_vs_ember/tokens.png) |
| Recorded time | [latency.png](../assets/vision_vs_ember/latency.png) |
| API attempts | [requests.png](../assets/vision_vs_ember/requests.png) |

![Vision and Ember localization comparison](../assets/vision_vs_ember/success.png)

[Summary data](../assets/vision_vs_ember/statistics.json)

### Vision and Codex agents

| Metric | Full-resolution image |
| --- | --- |
| Localization | [success.png](../assets/vision_vs_codex/success.png) |
| Input/output tokens | [tokens.png](../assets/vision_vs_codex/tokens.png) |
| Recorded time | [latency.png](../assets/vision_vs_codex/latency.png) |
| Recorded activity | [requests.png](../assets/vision_vs_codex/requests.png) |

![Vision and Codex localization comparison](../assets/vision_vs_codex/success.png)

[Summary data](../assets/vision_vs_codex/statistics.json)

## Rebuild the saved presentation figures

```bash
uv run python scripts/generate_saved_comparisons.py
```

The script reads these six logs under `artifacts/comparison/`:

| Method | Relative path |
| --- | --- |
| Vision minimal | `vision_first_hit/results.jsonl` |
| Ember minimal | `suite/ember/ember_agent_minimal/results.jsonl` |
| Ember high | `suite/ember/ember_agent_high/results.jsonl` |
| Luna high | `suite/codex/codex_luna_high/results.jsonl` |
| Terra high | `suite/codex/codex_terra_high/results.jsonl` |
| Astra high | `suite/codex/codex_astra_high/results.jsonl` |

It requires 50 unique cases per method with matching image hashes and queries,
then writes PNGs and `statistics.json` to the two `assets/` folders above.
These figures use IoU-only localization scoring and mean ± standard error.
Validate the underlying records and stopping protocols before interpreting a
cross-method ratio; pairing checks alone do not resolve inconsistent measurements.

Cost estimates use the saved model/date-specific rates in
[`scripts/comparison_pricing.json`](../scripts/comparison_pricing.json).
Cached input is discounted once, and output already includes reasoning.
These are API token estimates, not Codex subscription charges or provider bills.

The separate first-hit export is:

```bash
uv run python scripts/generate_first_hit_charts.py
```

It reads `artifacts/comparison/vision_first_hit/results.jsonl` and writes four
independent figures plus statistics under `artifacts/first_hit_figures/`.
Its curve is a post-hoc first-hit distribution from capped runs, not independent
policy reruns at every budget. Recorded request time includes replayed request
telemetry and is not the wall time spent replaying the run.

## Merge independent collection stages

For a complete, protocol-compatible suite collected using the standard runners:

```bash
uv run python -m vision.comparison_merge \
  artifacts/comparison/suite/codex/results.jsonl \
  artifacts/comparison/suite/ember/results.jsonl

uv run python -m vision.comparison_charts \
  --results artifacts/comparison/suite/combined/results.jsonl --output-dir assets
```

The merger rejects incomplete stages, duplicate conditions, mixed test/live
logs, and mismatched images, queries, truth, or experiment settings. It retains
source hashes and execution identities. Do not force evaluator-stopped first-hit
records into a final-answer suite whose scoring protocol differs.

A single suite invocation instead writes condition directories and
`results.jsonl` directly beneath its configured output directory. That log can
be passed to the same `vision.comparison_charts` entry point. Separate exports
require all six conditions: Vision minimal, Ember agent minimal/high, and the
three Codex-high agents. The standard exporter uses mean ± SE for usage/time
and Wilson intervals for success; this differs from the saved presentation
script described above. Optional combined layouts remain available:

```bash
uv run python -m vision.comparison_charts --results artifacts/comparison/results.json --layout four-panel --output artifacts/comparison/four_metrics.png
```

## Usage accounting

JSONL starts with a metadata record describing conditions, image count, and
completion status. Per-image records retain outputs, errors, model/reasoning
identity, timestamps, boxes, IoU, usage, and elapsed time. Partial logs remain
incomplete. Resume reconstructs completed rows without duplicating measurements.

Codex uses App Server events. Distinct code/tool invocation IDs are counted once,
including native `imageView`; image views are a subset of tool calls. One shell
call may perform several crops, so tool count is not crop count or model-request
count. Unknown internal forward-pass counts remain null.

Token extraction uses the latest cumulative thread totals, not the sum of
successive cumulative snapshots. Output includes reasoning and generated tool
content. Tool results contribute to later input. Cached input and reasoning
subsets must not be added again to input/output totals. These extraction semantics
follow the installed CLI’s [Responses usage conversion](https://github.com/openai/codex/blob/rust-v0.172.0/codex-rs/codex-api/src/sse/responses.rs#L133)
and [exec event serializer](https://github.com/openai/codex/blob/rust-v0.172.0/codex-rs/exec/src/event_processor_with_jsonl_output.rs#L120). Separate tool-input and
tool-output subtotals are unavailable. Incomplete runs retain partial diagnostic
observations without presenting them as complete totals.

Ember crop-agent traces retain HTTP attempts, response turns, tool calls, crop
coordinates, encoding hashes/dimensions, elapsed time, and reported token usage.
They do not export credentials, private reasoning text, or base64 image payloads.
Native-input token usage still does not reveal provider-internal image tiling.

Across systems, tokens, tool calls, API attempts, and wall time measure different
things. The presentation time charts mix Vision's summed request durations with
baseline end-to-end durations; their ratios are not validated wall-clock speedups.
All cases, including failures, belong in aggregate denominators. Missing usage
is unknown, never zero. See [measurement protocols](benchmarking.md#measurement-protocol).

## Synthetic benchmark charts

```bash
# Illustration only; not measured model performance.
uv run python generate_charts.py

# Measurements from a synthetic benchmark run.
uv run python generate_charts.py --results artifacts/benchmark/results.json --output artifacts/benchmark/measured_scaling_curve.png
```

The default illustration writes `assets/scaling_curve.png`. Its 90%-at-five-calls
shape is conceptual, not an achieved result. Measured plots use observed values
without forcing a curve shape and label mock data explicitly.
