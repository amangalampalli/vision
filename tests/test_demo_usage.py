"""Replay cost estimates preserve actual attempt-level token accounting."""

import unittest

from scripts.prepare_demo_samples import enrich_usage


class DemoUsageTests(unittest.TestCase):
    def fixture(self):
        first = {'input_tokens': 100, 'output_tokens': 20, 'cached_input_tokens': 40}
        second = {'input_tokens': 200001, 'output_tokens': 30, 'cached_input_tokens': 100001}
        replay = {'trajectory': [{'api_attempts': 1, 'total_calls': 1}, {'api_attempts': 1, 'total_calls': 2}], 'total_calls': 2}
        row = {'requested_model': 'muse-ember-1.0', 'attempts': 2,
               'usage': {key: first[key] + second[key] for key in first},
               'metrics': {'query_metrics': [
                   {'attempt_usage': [first], 'attempts': 1, 'elapsed_seconds': 1.25},
                   {'attempt_usage': [second], 'attempts': 1, 'elapsed_seconds': 2.5}]}}
        pricing = {'currency': 'USD', 'verified_date': '2026-12-01', 'models': {'muse-ember-1.0': {
            'input_per_million': .1, 'cached_input_per_million': .004,
            'output_per_million': .5, 'source': 'https://example.test/pricing'}}}
        return replay, row, pricing

    def test_cumulative_cost_discount_and_long_context_tier(self):
        replay, row, pricing = self.fixture()
        enrich_usage(replay, row, pricing)
        expected_first = (60 * .1 + 40 * .004 + 20 * .5) / 1e6
        expected_second = 3 * (100000 * .1 + 100001 * .004 + 30 * .5) / 1e6
        self.assertAlmostEqual(replay['trajectory'][0]['cumulative_cost_usd_estimate'], expected_first)
        self.assertAlmostEqual(replay['cost_usd_estimate'], expected_first + expected_second)
        self.assertEqual(replay['trajectory'][-1]['cumulative_usage'], row['usage'])
        self.assertEqual(replay['trajectory'][-1]['cumulative_request_elapsed_seconds'], 3.75)
        self.assertTrue(replay['replay'])
        self.assertIn('no new API cost', replay['pricing']['basis'])

    def test_incomplete_telemetry_is_rejected(self):
        replay, row, pricing = self.fixture()
        row['metrics']['query_metrics'][0]['attempt_usage'] = []
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            enrich_usage(replay, row, pricing)

    def test_mismatched_totals_are_rejected(self):
        replay, row, pricing = self.fixture()
        row['usage']['input_tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'totals'):
            enrich_usage(replay, row, pricing)
