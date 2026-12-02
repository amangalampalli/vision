"""Spatial partitioning with half-open absolute pixel coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

type BBox = tuple[int, int, int, int]


@dataclass(eq=False)
class VisualNode:
    """An arm in a quadtree; reward statistics include its descendants.

    Odd dimensions assign the extra pixel to the right/bottom children.
    ``subdivide`` is idempotent and never creates undersized children.
    """

    node_id: str
    bbox: BBox
    depth: int = 0
    parent: VisualNode | None = field(default=None, repr=False)
    children: list[VisualNode] = field(default_factory=list, repr=False)
    visits: int = 0
    cumulative_reward: float = 0.0
    mean_reward: float = 0.0
    is_terminal: bool = False
    max_depth: int = 4
    min_crop_size: int = 1

    def __post_init__(self) -> None:
        if len(self.bbox) != 4 or any(type(value) is not int for value in self.bbox):
            raise ValueError("bbox must contain four integer pixel coordinates")
        x1, y1, x2, y2 = self.bbox
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have positive area and nonnegative coordinates")
        if type(self.depth) is not int or type(self.max_depth) is not int:
            raise ValueError("depth and max_depth must be integers")
        if self.depth < 0 or self.max_depth < self.depth:
            raise ValueError("depth must be between zero and max_depth")
        if type(self.min_crop_size) is not int or self.min_crop_size < 1:
            raise ValueError("min_crop_size must be a positive integer")
        self.is_terminal = self.is_terminal or (
            self.depth >= self.max_depth
            or (x2 - x1) // 2 < self.min_crop_size
            or (y2 - y1) // 2 < self.min_crop_size
        )

    def subdivide(self) -> list[VisualNode]:
        """Create TL, TR, BL, BR children, or return existing/terminal children."""
        if self.children or self.is_terminal:
            return self.children
        x1, y1, x2, y2 = self.bbox
        xm, ym = (x1 + x2) // 2, (y1 + y2) // 2
        boxes = [(x1, y1, xm, ym), (xm, y1, x2, ym), (x1, ym, xm, y2), (xm, ym, x2, y2)]
        self.children = [
            VisualNode(
                node_id=f"{self.node_id}_{index}",
                bbox=box,
                depth=self.depth + 1,
                parent=self,
                max_depth=self.max_depth,
                min_crop_size=self.min_crop_size,
            )
            for index, box in enumerate(boxes)
        ]
        return self.children

    def crop_image(self, source_image: Image.Image) -> Image.Image:
        """Copy the exact source pixels; never resize, resample, or pad."""
        if self.bbox[2] > source_image.width or self.bbox[3] > source_image.height:
            raise ValueError("node bbox extends beyond source image")
        return source_image.crop(self.bbox)


class VisualTree:
    """A quadtree bounded by depth and the minimum child edge length."""

    def __init__(
        self,
        image: Image.Image,
        max_depth: int = 4,
        min_crop_size: int = 64,
    ) -> None:
        self.max_depth = max_depth
        self.min_crop_size = min_crop_size
        self.root = VisualNode(
            "0",
            (0, 0, image.width, image.height),
            max_depth=max_depth,
            min_crop_size=min_crop_size,
        )
