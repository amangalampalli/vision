"""Real-data figures require a complete evaluation rather than a selected showcase."""

import json
import tempfile
import unittest
from pathlib import Path

from vision.charts import generate_scaling_chart


class RealChartTests(unittest.TestCase):
    def test_partial_results_cannot_be_presented_as_full_dataset_curves(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            report = {
                "evaluation_kind": "real_dataset_localization",
                "complete": False,
                "expected_samples": 50,
                "evaluated_samples": 49,
                "summary": [
                    {
                        "method": "vision_ucb",
                        "budget": 12,
                        "mean_calls": 8,
                        "retrieval_accuracy": 1.0,
                        "samples": 49,
                    }
                ],
            }
            for complete in [False, True]:
                report["complete"] = complete
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "Complete every dataset case"):
                    generate_scaling_chart(Path(directory) / "plot.png", results=path)

    def test_complete_report_supports_each_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            row = {
                "method": "vision_ucb",
                "budget": 12,
                "mean_calls": 8,
                "retrieval_accuracy": 0.5,
                "samples": 50,
            }
            report = {
                "evaluation_kind": "real_dataset_localization",
                "mode": "custom",
                "complete": True,
                "expected_samples": 50,
                "evaluated_samples": 50,
                "summary": [row, {**row, "method": "bayesian_spatial"}],
                "source_summary": [
                    {**row, "source": "vstar", "samples": 25},
                    {
                        **row,
                        "method": "bayesian_spatial",
                        "source": "vstar",
                        "samples": 25,
                    },
                ],
                "settings": {"iou_threshold": 0.5},
            }
            path.write_text(json.dumps(report))
            output = generate_scaling_chart(
                Path(directory) / "plot.png", results=path, source="vstar"
            )
            self.assertGreater(output.stat().st_size, 10000)
            with self.assertRaisesRegex(ValueError, "No measured source"):
                generate_scaling_chart(
                    Path(directory) / "missing.png", results=path, source="dota"
                )
