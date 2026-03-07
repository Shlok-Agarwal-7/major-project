import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Dict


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
    active_indices = np.where(active_targets)[0]

    if len(active_indices) == 0:
        return {}

    # cost matrix: distance from each pursuer to each active target
    cost = np.zeros((n_pursuers, len(active_indices)), dtype=np.float64)
    for i in range(n_pursuers):
        for j_idx, j in enumerate(active_indices):
            cost[i, j_idx] = np.linalg.norm(pursuer_positions[i] - target_positions[j])

    row_ind, col_ind = linear_sum_assignment(cost)

    assignment: Dict[int, int] = {}
    assigned_pursuers = set()
    for r, c in zip(row_ind, col_ind):
        assignment[int(r)] = int(active_indices[c])
        assigned_pursuers.add(int(r))

    # unassigned pursuers get the nearest active target (greedy)
    for i in range(n_pursuers):
        if i not in assigned_pursuers:
            dists = np.linalg.norm(
                target_positions[active_indices] - pursuer_positions[i], axis=1
            )
            assignment[i] = int(active_indices[np.argmin(dists)])

    return assignment
