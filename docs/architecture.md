# Search architecture

[Documentation index](README.md) · [Project overview](../README.md)

All commands run from the repository root.

## Bayesian spatial search

New website runs and the CLI demo default to Bayesian search. Choose **UCB** in
the website's policy selector, or use `run_demo.py --policy ucb`, to retain the
original baseline. Library callers select `policy="bayesian"`; the library
constructor keeps `policy="ucb"` as its default.

The Bayesian policy maintains a normalized distribution over disjoint quadtree
leaf cells plus an absent state. A parent region's probability is the sum of
its leaf masses. It preserves location evidence rather than averaging child
confidence into a parent reward. Each observation updates this distribution
using explicit score-bin likelihoods. Region proposals are assessed before
expansion, and native-resolution verification is an available search action.
The same region/action is not repeatedly queried to accumulate artificial
certainty. Retries still consume the shared request budget.

Action selection enumerates possible observations and uses deterministic two-step
lookahead to estimate the probability of correct verification. On the final
available call it uses one-step planning. Candidate pruning keeps computation
bounded. This is approximate planning under a stated observation model, not a
claim of globally optimal search. A search can finish early when no distinct
actions remain; this is reported as `search_exhausted`.

Without a supplied profile, likelihoods are heuristic engineering defaults.
With a matching learned Ember profile, the policy uses smoothed empirical
likelihoods from separate calibration data. The viewer identifies the active
observation model; a profile’s presence does not guarantee calibration in a new domain.
The model assumes one target location (or absence); target extent across cell
boundaries and dependence between overlapping model responses remain modeling
limitations. Calibration requires separate pilot data before claiming improved
accuracy on the 50-case evaluation set.

The viewer shows before/after probabilities for TL, TR, BL, BR and absent, plus
a standalone shifting probability field, an optional source-image overlay, entropy,
and the selected action's lookahead value. Model confidence and spatial posterior
are labeled separately. Recorded snapshots support faithful backward inspection.

In Bayesian mode the right pane replaces the UCB tree with a probability field.
The field interpolates between recorded before/after beliefs; smoothing is a
visual treatment and the labeled region totals remain authoritative. Use
**Overlay probability on image** to show or hide that field over the source
image. **Ground truth** independently reveals the reference annotation; it never
changes Bayesian inference. UCB tree and visit/UCT controls appear only for the
UCB baseline. Bayesian verification is terminal; `--exhaust-budget` applies only
to the UCB demo policy.

## UCB baseline and shared result semantics

1. The root receives one macro assessment, resized only if necessary to fit
   within 1024×1024 while retaining aspect ratio.
2. UCT descends to an unexpanded node. Unvisited children have infinite
   priority; visited children use `mean + c * sqrt(log(parent.visits) / visits)`.
   With probability epsilon, selection instead samples a random expandable
   frontier node.
3. A selected nonterminal node subdivides and its first unvisited child is
   evaluated, including when the selected parent has not been directly observed.
   Every subsequent crop uses the original image without resizing.
4. Nodes at `max_depth`, or too small to produce four children with both edges
   at least `min_crop_size`, receive micro verification. Odd dimensions give the
   extra pixel to right/bottom children; no source pixels are dropped.
5. Macro rewards are presence probabilities. Confirmed micro detections earn
   their confidence; verified negatives earn **zero**, even when confidence in
   absence is high. Rewards propagate through all ancestors.

`budget` includes the root call **and every retry attempt**. There is no hidden
`budget + 1` request. `total_calls` counts attempts; `trajectory` counts successful
assessments and records each assessment's attempt count, absolute box, patch
dimensions, response, reward, selected UCT score, and running best candidate.
Unvisited UCT scores serialize as `null`, not nonstandard JSON infinity.
Completed engines cache their result; a failed engine must be replaced to start
a new budget.

`best_node` is the directly inspected node with the highest current empirical
mean reward (deeper nodes win ties), including descendant rewards.
`best_bbox` is that node's verified localization when available, or its full
crop otherwise. Because a broad proposal can outscore a genuine confirmation,
`verified_node` and `verified_bbox` separately retain the highest-confidence
positive verification. `target_detected` indicates that a confirmation exists;
`confidence` then describes that confirmation. Use `verified_bbox` for retrieval
evaluation. Otherwise `confidence` describes the best proposal/assessment.

The algorithm is a heuristic: low budgets can miss targets, early errors can
misdirect selection, and targets across quadrant boundaries can be fragmented.
No exhaustive sweep is performed by the active method. Overlapping crops,
multiple simultaneous detections, and calibrated probabilistic guarantees are
outside this implementation.

## Calibration and coordinates

See [calibration](calibration.md) for fitting likelihoods and [the Python API](getting-started.md#python-api) for coordinate conventions. Source pixels remain native in selected crops; provider-internal preprocessing is outside the controller’s control.
