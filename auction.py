import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Dict


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def compute_assignment(
    pursuer_positions: np.ndarray,
    target_positions: np.ndarray,
    active_targets: np.ndarray,
) -> Dict[int, int]:
    """
    Auction-based target assignment using the Hungarian algorithm.

    Builds a cost matrix of distances, then solves the optimal assignment
    so each pursuer is matched to a target that minimizes total distance.

    When there are more pursuers than active targets, excess pursuers are
    assigned to the nearest active target (greedy fallback).
    """
    n_pursuers = pursuer_positions.shape[0]
    active_indices = list(np.where(active_targets)[0].astype(int))

    if len(active_indices) == 0:
        return {}

    n_a = len(active_indices)

    if n_pursuers > n_a:
        unassigned = set(range(n_pursuers))
        assignment: Dict[int, int] = {}
        for j in sorted(active_indices):
            if not unassigned:
                break
            best_i = min(
                unassigned,
                key=lambda i: (_dist(pursuer_positions[i], target_positions[j]), i),
            )
            assignment[best_i] = j
            unassigned.remove(best_i)
        for i in unassigned:
            dists = np.array(
                [_dist(pursuer_positions[i], target_positions[j]) for j in active_indices],
                dtype=np.float64,
            )
            assignment[i] = int(active_indices[int(np.argmin(dists))])
        return assignment

    cost = np.zeros((n_pursuers, n_a), dtype=np.float64)
    for i in range(n_pursuers):
        for j_idx, j in enumerate(active_indices):
            cost[i, j_idx] = _dist(pursuer_positions[i], target_positions[j])
    row_ind, col_ind = linear_sum_assignment(cost)
    return {int(r): int(active_indices[int(c)]) for r, c in zip(row_ind, col_ind)}
