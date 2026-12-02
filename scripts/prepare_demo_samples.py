"""Publish five selected saved successes to the local viewer without inference."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from typing import Any

from vision.bayesian import BayesianConfig, BayesianSpatialSearch
from vision.quadtree import VisualNode

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    'vstar-sa_4460': 'Slippers on a boat',
    'vstar-sa_7065': 'Bus in a mountain village',
    'dota-val-P1230': 'Plane in satellite imagery',
    'vstar-sa_38669': "Woman’s handbag in a park",
    'dota-val-P1384': 'Baseball diamond in aerial imagery',
}


def enrich_usage(replay: dict[str, Any], row: dict[str, Any], pricing: dict[str, Any]) -> None:
    """Attach cumulative recorded usage and rate-based estimates, never new spend."""
    metrics = row['metrics']['query_metrics']
    if len(metrics) != len(replay['trajectory']):
        raise ValueError('Query telemetry and replay inspection counts differ')
    model = row['requested_model']
    rates = pricing['models'][model]
    usage = dict.fromkeys(('input_tokens', 'output_tokens', 'cached_input_tokens'), 0)
    cost = 0.0
    calls = 0
    elapsed = 0.0
    for entry, query in zip(replay['trajectory'], metrics, strict=True):
        attempts = query['attempt_usage']
        if len(attempts) != query['attempts'] or query['attempts'] != entry['api_attempts']:
            raise ValueError('Recorded attempt usage is incomplete')
        for attempt in attempts:
            if any(type(attempt.get(key)) is not int or attempt[key] < 0 for key in usage):
                raise ValueError('Recorded token counts must be nonnegative integers')
            input_tokens = attempt['input_tokens']
            cached = attempt['cached_input_tokens']
            output_tokens = attempt['output_tokens']
            if cached > input_tokens:
                raise ValueError('Cached tokens exceed input tokens')
            tier = 3 if input_tokens > 200000 else 1
            cost += tier * ((input_tokens - cached) * rates['input_per_million']
                            + cached * rates['cached_input_per_million']
                            + output_tokens * rates['output_per_million']) / 1e6
            for key in usage:
                usage[key] += attempt[key]
        calls += len(attempts)
        if calls != entry['total_calls']:
            raise ValueError('Recorded cumulative API counts do not align')
        duration = query['elapsed_seconds']
        if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0:
            raise ValueError('Invalid recorded request duration')
        elapsed += duration
        entry.update(cumulative_usage=dict(usage), cumulative_cost_usd_estimate=cost,
                     request_elapsed_seconds=duration,
                     cumulative_request_elapsed_seconds=elapsed)
    if calls != replay['total_calls'] or calls != row['attempts'] or usage != row['usage']:
        raise ValueError('Recorded totals do not match the replay')
    replay.update(replay=True, usage=dict(usage), cost_usd_estimate=cost,
                  pricing={'model': model, 'currency': pricing['currency'],
                           'verified_date': pricing['verified_date'], 'source': rates['source'],
                           'rates': rates,
                           'basis': 'Estimated original run cost from recorded per-attempt tokens; cached input discounted, output includes reasoning. Replay makes no API calls and incurs no new API cost.'})


def main() -> None:
    """Validate full evaluation coverage and export frontend-ready replay metadata."""
    manifest = ROOT / 'artifacts/datasets/vision50/manifest.json'
    source = ROOT / 'artifacts/comparison/vision_first_hit'
    output = ROOT / 'artifacts/evaluation/vision50'
    records = {r['id']: r for r in json.loads(manifest.read_text())['records']}
    report = json.loads((source / 'results.json').read_text())
    plan = json.loads((source / 'run.json').read_text())
    profile = plan['configuration']['vision_calibration_profile']
    observation_model = BayesianSpatialSearch(
        VisualNode('0', (0, 0, 1, 1), max_depth=0),
        BayesianConfig(likelihood_profile=profile),
    ).metadata()
    pricing = json.loads((ROOT / 'scripts/comparison_pricing.json').read_text())
    rows = {r['case_id']: r for r in report['results']}
    if not report['complete'] or len(report['results']) != 50 or set(rows) != set(records):
        raise ValueError('Expected complete, paired 50-image results')
    fingerprint = report['run_fingerprint']
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    demos = []
    prepared = {}
    for identifier, title in SAMPLES.items():
        row, record = rows[identifier], records[identifier]
        if not row['retrieval_correct'] or row.get('error') or row['iou'] < .5:
            raise ValueError(f'Not a successful measured case: {identifier}')
        if row['input_image_sha256'] != record['image_sha256'] or row['query'] != record['query']:
            raise ValueError(f'Dataset mismatch: {identifier}')
        replay = json.loads((source / 'replays' / f'{identifier}-vision.json').read_text())
        if not replay['trajectory'] or replay['total_calls'] != row['attempts']:
            raise ValueError(f'Incomplete replay: {identifier}')
        enrich_usage(replay, row, pricing)
        replay.update(case_id=identifier, query=row['query'], mode='ember',
                      image_size=row['input_dimensions'], image_url=f'/cases/{identifier}/image',
                      ground_truth={'bbox': row['ground_truth_bbox']}, budget=150,
                      title=title, iou=row['iou'], observation_model=observation_model)
        relative = f'replays/{identifier}.json'
        prepared[relative] = replay
        demos.append({'id': identifier, 'title': title, 'iou': row['iou'],
                      'total_calls': row['attempts'], 'replay_path': relative})
    for relative, replay in prepared.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(replay, indent=2) + '\n')
    common = {'manifest_sha256': manifest_hash, 'run_fingerprint': fingerprint}
    (output / 'results.json').write_text(json.dumps({**common, 'mode': 'ember', 'complete': True,
        'expected_samples': 50, 'evaluated_samples': 50, 'stopping_source': 'ground_truth_evaluator',
        'source_results': str(source / 'results.json')}, indent=2) + '\n')
    (output / 'demos.json').write_text(json.dumps({**common, 'status': 'ready', 'demos': demos}, indent=2) + '\n')
    print(f'Prepared {len(demos)} measured demo replays in {output}')


if __name__ == '__main__':
    main()
