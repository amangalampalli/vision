# Benchmarking and measurement protocols

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

## Reproducible benchmarks

```bash
# Full high-resolution comparison; offline by explicit choice.
uv run python -m vision.benchmark --mock --trials 5 --width 4096 --height 4096

# Quick smoke test with positive and negative fixtures.
uv run python -m vision.benchmark --mock --trials 3 --width 1024 --height 1024 --output-dir artifacts/benchmark
```

Conditions use the **same seeded fixtures**: one downsampled verification call,
a complete 4×4 native grid (16 calls), and adaptive budgets 4, 6, 8, 10, and 12.
Both baselines permit one attempt per patch to preserve their fixed budgets.
Vision retries consume its configured budget. Failed calls are recorded as
errors and count toward call/cost totals; failed evaluations are never credited
as correct negatives.

The output contains `results.json` (configuration, provenance, per-trial rows,
aggregates and truth), `results.csv`, and `ground_truth.json`. Identification
accuracy measures correct presence/absence across all fixtures. Retrieval
accuracy requires a verified positive with IoU at least the chosen threshold
and includes **positive fixtures only**. The default `--iou-threshold 0.1` is
deliberately permissive for tiny targets; use `--iou-threshold 0.5` for stricter
localization. Default negative fraction is 0.2, rounded to a whole trial count.

Costs remain `null` unless `--cost-per-call` is supplied. That value is a
caller-provided fixed estimate multiplied by attempted calls, not Meta pricing
or a billing quote. Actual image-token cost depends on patch resolution and
model processing, so equal call counts do not imply equal compute or dollar cost.

## Evaluate all 50, then curate the website demos

The real-data evaluator keeps aggregate measurements separate from the selected
website demonstrations. Planning is the default and makes no model calls:

```bash
uv run python -m vision.evaluation --plan
# Requires META_MODEL_API_KEY; explicitly executes or resumes measured work.
uv run python -m vision.evaluation --run
```

The default plan covers every case (25 from each source), with a maximum of
3,450 attempted calls: one single-shot request, a 16-tile grid, one UCB search
capped at 12 attempts, and separate Bayesian runs at budgets 4/6/8/10/12 per image.
UCB and grid curves use recorded prefixes. Bayesian curves use independent
known-budget runs because the planning horizon changes near the budget limit.
Search stops on positive verification at confidence ≥ 0.95; correct retrieval
additionally requires IoU ≥ 0.5 against the declared target. A confident wrong
box remains a failure. Only localization is scored, not the V*Bench attribute
answer. Both UCB and Bayesian spatial search remain in aggregate results;
Thompson sampling is not implemented.

Checkpoints, per-case trajectories, CSV/JSON results, source-specific summaries,
and ranked demo metadata are written under `artifacts/evaluation/vision50/`.
Resume requires matching image bytes, manifest, model, settings, and evaluator
code. Completed failures are retained. Unresolved in-flight checkpoints are
refused to avoid silently repeating potentially billed requests. Authentication
and payment errors pause the run rather than consuming the remaining request
budget. No-key execution fails clearly; it never silently switches to mock.

Generate curves after every declared case has been evaluated:

```bash
uv run python generate_charts.py --results artifacts/evaluation/vision50/results.json --output artifacts/evaluation/vision50/scaling_all.png
uv run python generate_charts.py --results artifacts/evaluation/vision50/results.json --source vstar --output artifacts/evaluation/vision50/scaling_vstar.png
uv run python generate_charts.py --results artifacts/evaluation/vision50/results.json --source dota --output artifacts/evaluation/vision50/scaling_dota.png
```

Partial evaluations cannot produce a full-dataset curve. Failed evaluations stay
in the denominator. The optional cost rate is an estimate per actual attempt;
no provider billing price is assumed. `--mock` is available only as an explicit
pipeline diagnostic and is never presented as Ember performance.

The optional evaluator can write ranked demo metadata after completion. The
current curated showcase exporter is documented in [the viewer guide](viewer.md#prepare-the-five-saved-demonstrations). Demo selection never changes aggregate statistics.

Choose and freeze search-policy settings using separate pilot examples before
running the 50-case comparison; selecting showcase successes afterward is for
presentation and is not a substitute for the aggregate result.

## Agent-loop task-completion comparison

The default comparison uses all 50 paired images once per method: a Codex agent
loop that may crop/inspect with local code, and Bayesian Vision without an
experimental call cap. Planning never invokes a model:

```bash
uv run python -m vision.comparison --provider both
# Optional smaller, predeclared pilot plan:
uv run python -m vision.comparison --provider both --count 5 --output-dir artifacts/comparison/pilot
```

Actual execution requires `--run`, an explicit Codex `--model`, and the Ember key
when comparing both providers. Planning never invokes a model.
The adapter is tested using simulated subprocess events. It uses fresh temporary
workspaces, neutral input filenames, structured output, disabled plugins/network
search, and CLI sandboxing. This reduces incidental context access but is not a
complete filesystem secrecy boundary; agent tool activity must be audited.
Reference boxes and answers are not included in prompts. Direct-image mode is
an explicit diagnostic option, not the primary agent-loop baseline.

Reports retain provider-reported input/output/cached-input tokens, wall-clock
latency including process startup and planning, model-request counts when
actually exposed, observed tool executions, predicted boxes, and IoU. Codex CLI
invocations and tool calls are not model forward passes; unavailable model-query
counts remain null. Failed/timeout agent loops retain partial trace diagnostics
without presenting partial token counts as complete totals. Cached input tokens
are already included in input totals. Different providers' tokens are not equal
hardware compute, and dollar cost stays unknown without billing/pricing data.

```bash
uv run python -m vision.comparison_charts --results artifacts/comparison/results.json --layout four-panel --output artifacts/comparison/four_metrics.png
```

The optional four-panel figure shows aggregate input/output usage, observable
requests, latency, and overall localization success. All paired images, including
failures, remain in the success denominator. This task-completion experiment
does not produce a compute-budget scaling curve. The example under `artifacts/comparison/sample/` is
prominently labeled illustrative and contains invented layout data only.

Predicted bounding boxes are drawn independently from ground truth with a
confidence label, absolute coordinates, and pixel dimensions. A later negative
inspection does not hide an earlier positive prediction; rewinding never reveals
predictions from future steps. The image and crop overlays have their own
**Predicted target** toggle.

The paired comparison defaults to **all 50 held-out images, once per method**.
It saves `statistics.json` with means and standard errors across images for
input/output/total tokens, elapsed time, and observable requests. Successful-run
request averages and total requests per successful target are reported separately;
the latter includes failed-run spending. Missing measurements have explicit
coverage and do not become zero. Success rates include every image, with standard
errors and 95% Wilson intervals; ratio uncertainty uses a seeded image bootstrap.

The primary figure plots aggregate performance: usage/time bars with standard
errors and overall success with 95% Wilson intervals. Legacy completion-curve
utilities are opt-in diagnostics and are not part of this experiment's primary
results. Once measured results exist, `video_candidates.json`
selects up to two correct paired runs near typical latency, preferring source
variety and requiring observed Codex tool activity. It does not require Vision
to win, and demo selection never changes the full-set statistics.


### Default comparison protocol: unbudgeted task completion

Run both methods once on each of the 50 held-out images. There is no experimental
token limit, model-call ceiling, or default agent wall-time cap. Vision uses
rolling two-step lookahead (`budget=None`) and stops on verification or exhaustion
of distinct region/actions. Codex finishes when its agent returns a result or a
provider/process failure occurs. Provider context limits and request failures
are recorded; “unbudgeted” does not mean providers have infinite capacity.
The website's configurable demo budget and the older optional budget-sweep
evaluator are separate from this primary comparison protocol.

Collect actual consumption and success, then report input/output/total tokens,
wall-clock time, observed requests, and overall success with uncertainty.
Efficiency ratios include total tokens, seconds, and observable requests spent
across all runs divided by successful targets. Unknown Codex internal query
counts remain unknown; one CLI invocation is not one model query. Optional
`--timeout` or `--vision-budget` caps are diagnostic settings and are recorded
if explicitly requested. A true scaling study would require a separately
specified experiment that varies a comparable resource limit.

## Fixed reasoning baselines and native-image Ember control

The comparison suite predeclares these Codex agent presets at **high** reasoning:
`gpt-6-luna`, `gpt-6.1-terra`, and `gpt-6.2-astra`. The adapter passes the reasoning
setting explicitly to App Server thread/turn requests; JSON/CSV rows and resume
fingerprints record it. Server-resolved model and reasoning settings are checked
before the model turn starts and retained separately from requested settings.
Changing reasoning levels invalidates compatible
resume checks and requires a matching calibration profile.

```bash
# Plan only: three Codex-high baselines + Vision minimal + Ember agent minimal/high.
uv run python -m vision.comparison_suite
```

Ember agent minimal and high are both required conditions in the complete suite.
The full matrix is 300 image-level runs across all 50 images; each independent
stage described below contains 150 runs. Vision runs once per image, not again
for each Codex model. Each Ember agent starts with the full native image and may call `inspect_region`
to choose its own lossless crops. The model controls those decisions; the
Bayesian controller is not used in these baselines. All inputs remain native resolution;
provider-internal preprocessing is outside the runner's control.

The existing Vision setting remains explicitly **minimal** until changed.
Vision minimal versus Ember agent minimal is the matched model/reasoning control
for the search strategy. Raw Ember high is the stronger-setting comparison.
Vision minimal versus the three Codex-high agents is the system comparison.
Meta's docs confirm Ember supports high reasoning:
[reasoning controls](https://dev.meta.ai/docs/reasoning).

Ember reasoning is configurable in collection (`--reasoning-effort`), the demo,
viewer, and budget-sweep evaluator (`--ember-reasoning-effort`). Comparison
settings separately expose `--codex-reasoning-effort`,
`--vision-reasoning-effort`, and `--ember-reasoning-effort`. Collect calibration
at the same reasoning level as the search that will use it; a minimal profile
cannot silently be reused for high reasoning. Plans do not invoke models;
`--run` remains required for actual comparison or collection.

## Independent collection stages

### Collect independent Codex and Ember stages

The stages are independent. The Codex stage needs Codex authentication/model
access and does not require an Ember key or a fitted calibration profile.
Omit `--run` from either stage command to inspect its plan without inference.

```bash
# Stage 1: Luna, Terra, Astra at high reasoning, 50 images each.
uv run python -m vision.comparison_suite --group codex --run

# Stage 2: after Ember calibration has been collected and fitted.
# Runs Vision minimal once, plus Ember-agent minimal and high.
uv run python -m vision.comparison_suite --group ember --run \
  --vision-calibration-profile artifacts/calibration/mixed40/ember/profile.json
```

Defaults write independent stage logs and per-condition checkpoints under:

```text
artifacts/comparison/suite/
  codex/
    results.jsonl
    codex_luna_high/results.jsonl
    codex_terra_high/results.jsonl
    codex_astra_high/results.jsonl
  ember/
    results.jsonl
    vision_bayesian_minimal/results.jsonl
    ember_agent_minimal/results.jsonl
    ember_agent_high/results.jsonl
```

Repeating an unchanged stage command resumes its own checkpoints. The Ember
stage never invokes the Codex stage. An explicit `--output-dir` overrides the
selected stage's default directory. Keep the dataset, case selection, and input
settings fixed across stages.



## Measurement protocol

Every case records UTC start/completion times, runtime/package versions,
requested and available reported model settings, source/query identifiers,
predicted and ground-truth boxes, raw confidence, IoU, errors, and usage.
The shared scoring protocol defines success as an error-free positive detection
with confidence at least 0.95 and IoU at least 0.5. Stage merging verifies that
the scoring protocol matches as well as the selected cases and source pixels.
This is confidence-gated localization success on target-present examples;
the raw fields allow alternate offline scoring without rerunning inference.

Elapsed time covers prepared-image input through completed assessment, including
search, encoding, subprocess/tool work or API requests, and response validation.
Common source decoding/hashing and optional replay/checkpoint/result writes are
excluded. Runtime timestamps expose that independently collected stages may have
different service conditions; they do not make those conditions identical.

The real Ember stage requires an explicit, fully calibrated Ember profile before
any model calls. The Codex stage remains independent of that profile and key.
Failures remain in accuracy denominators and missing usage is never zero-filled.
No model is asked to generate extra activity diagnostics. App Server tool counts
cannot establish exact crop counts inside code or provider-internal forward-pass counts.
The unbounded runs support observed token/time efficiency and success across the
50 cases; fixed-budget policy scaling and target-absent false-positive rates
require different experiments.



## Observable Ember crop-agent baselines

The six-condition suite uses `ember_agent_minimal` and `ember_agent_high`
instead of one-shot Ember baselines. Both receive the full native image and the
target query, then choose their own crops through `inspect_region(x1,y1,x2,y2)`.
Coordinates always refer to the original image. Invalid tool requests return
recoverable tool errors; no crop is silently resized, guessed, or chosen using
the reference annotation. A valid final response returns an original-image
bounding box or an explicit negative answer. There is no experimental turn or
token cap by default. Codex retains its code tools; Ember uses an explicit crop
tool, and that tool-set difference is part of the declared system comparison.

Cached JSONL rows and `traces/{case_id}-ember.json` retain HTTP attempt counts,
completed response turns, observed tool calls, request/crop elapsed times, crop
coordinates, source/crop PNG hashes, dimensions, encoding sizes, detail settings,
and per-request input/output/cached/reasoning token counts where reported.
Reasoning tokens are part of completion tokens, never an additional total.
Unknown values remain null. A request failure preserves available partial usage.
Private reasoning text, credentials, and base64 image payloads are not exported.

The conversation retains the original image and all requested crops, so traces
also report newly introduced image pixels and image pixels resent as context.
These pixel counts are not converted into guessed tokens. Token usage comes
from the API response. Raw-image requests can report tokens too; the agent loop
adds visibility into explicit crop choices and repeated requests, not visibility
into the provider's internal tiling, resizing, or model forward passes.

`--provider ember` selects the agent baseline. `--ember-mode direct` retains
a separately labeled one-shot diagnostic, outside the required suite. Cache
fingerprints include the agent prompt/tool schema and mode, so old direct-image
results cannot masquerade as agent measurements. Plot folders remain
`assets/vision_vs_ember/` and `assets/vision_vs_codex/`.


See [results and figures](results.md) for offline merging, usage accounting,
and the eight separate exported comparison images.
