"""Offline checks for DOTA coordinate conversion and unique-target curation."""

import unittest

from vision.data_dota import (
    DotaObject,
    axis_aligned_bbox,
    parse_annotations,
    select_target,
)


class DotaTests(unittest.TestCase):
    def test_polygon_hull_is_half_open_and_clipping_is_explicit(self) -> None:
        box, clipped = axis_aligned_bbox(
            (-2.2, 3.1, 12.2, 2.0, 13.5, 9.9, -1.1, 10.2), 12, 10
        )
        self.assertEqual(box, (0, 2, 12, 10))
        self.assertTrue(clipped)
        self.assertEqual(
            axis_aligned_bbox((1, 2, 5, 2, 5, 8, 1, 8), 100, 100), ((1, 2, 5, 8), False)
        )
        for polygon in [
            (0, 0),
            (0, 0, 0, 0, 0, 0, 0, 0),
            (0, 0, float("nan"), 2, 3, 4, 5, 6),
        ]:
            with self.assertRaises(ValueError):
                axis_aligned_bbox(polygon, 10, 10)

    def test_parser_preserves_original_polygon_and_difficulty(self) -> None:
        rows = parse_annotations(
            b"imagesource:GoogleEarth\ngsd:0.5\n1 2 5 2 5 8 1 8 small-vehicle 1\n"
        )
        self.assertEqual(
            rows, [DotaObject((1, 2, 5, 2, 5, 8, 1, 8), "small-vehicle", True)]
        )
        with self.assertRaises(ValueError):
            parse_annotations(b"1 2 3 4 5 6 7 8 ship 2")

    def test_unique_target_counts_even_difficult_competing_instances(self) -> None:
        poly = (10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0)
        objects = [
            DotaObject(poly, "ship", False),
            DotaObject(poly, "ship", True),
            DotaObject((10, 10, 30, 10, 30, 30, 10, 30), "storage-tank", False),
        ]
        target = select_target(objects, 4096, 4096)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target["target_label"], "storage-tank")
        self.assertEqual(target["query"], "the storage tank")
        self.assertEqual(target["target_policy"], "unique_class_instance")
        self.assertEqual(len(target["target_bboxes"]), 1)
        self.assertEqual(target["target_difficult"], [False])

    def test_only_subpercent_nondifficult_targets_are_eligible(self) -> None:
        big = DotaObject((0, 0, 200, 0, 200, 200, 0, 200), "harbor", False)
        difficult = DotaObject((1, 1, 2, 1, 2, 2, 1, 2), "ship", True)
        self.assertIsNone(select_target([big, difficult], 1000, 1000))
        small = DotaObject((1, 1, 11, 1, 11, 11, 1, 11), "plane", False)
        target = select_target([big, small], 1000, 1000)
        assert target is not None
        self.assertEqual(target["target_label"], "plane")
        self.assertEqual(target["target_area_fraction"], 0.0001)
