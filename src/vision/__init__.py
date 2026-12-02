"""Active visual search with spatial Bayesian planning or a UCT baseline."""

from .bandit import HierarchicalUCB, UCTBandit
from .bayesian import BayesianConfig, BayesianSpatialSearch
from .client import EmberClient, MockClient, PatchClient
from .core import Inspection, SearchResult, VisionSearchEngine
from .environment import load_environment
from .quadtree import BBox, VisualNode, VisualTree

load_environment()

__all__ = [
    "BBox",
    "BayesianConfig",
    "BayesianSpatialSearch",
    "EmberClient",
    "HierarchicalUCB",
    "Inspection",
    "MockClient",
    "PatchClient",
    "SearchResult",
    "UCTBandit",
    "VisionSearchEngine",
    "VisualNode",
    "VisualTree",
]
