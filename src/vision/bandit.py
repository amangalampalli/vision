"""UCT selection and reward backpropagation over spatial arms."""

from __future__ import annotations

import math
import random

from .quadtree import VisualNode


class HierarchicalUCB:
    """UCB1 tree policy with occasional random frontier exploration."""

    def __init__(
        self,
        c_param: float = 1.414,
        epsilon: float = 0.05,
        *,
        seed: int | None = None,
    ) -> None:
        if not math.isfinite(c_param) or c_param < 0:
            raise ValueError("c_param must be finite and nonnegative")
        if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between zero and one")
        self.c_param = c_param
        self.epsilon = epsilon
        self._random = random.Random(seed)

    def uct_score(self, node: VisualNode) -> float:
        """Return infinity for an unvisited arm; otherwise the UCT score."""
        if node.visits == 0:
            return math.inf
        parent_visits = node.parent.visits if node.parent is not None else node.visits
        return node.mean_reward + self.c_param * math.sqrt(
            math.log(max(1, parent_visits)) / node.visits
        )

    def select_arm(self, root: VisualNode) -> VisualNode:
        """Traverse to a leaf, prioritizing unseen children at each branch."""
        if self._random.random() < self.epsilon:
            frontier: list[VisualNode] = []
            pending = [root]
            while pending:
                node = pending.pop()
                if node.children:
                    pending.extend(reversed(node.children))
                elif not node.is_terminal:
                    frontier.append(node)
            if frontier:
                return self._random.choice(frontier)
        node = root
        while node.children:
            node = max(node.children, key=self.uct_score)
        return node

    def backpropagate(self, node: VisualNode, reward: float) -> None:
        """Update the inspected arm and every ancestor with one observation."""
        if not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("reward must be finite and between zero and one")
        current: VisualNode | None = node
        while current is not None:
            current.visits += 1
            current.cumulative_reward += reward
            current.mean_reward = current.cumulative_reward / current.visits
            current = current.parent


# Descriptive alias for callers that prefer the module's policy name.
UCTBandit = HierarchicalUCB
