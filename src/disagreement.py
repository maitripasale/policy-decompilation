"""
Where do decompiled programs disagree with the original policy?

Every test step is put in exactly one category (checked in this order):

    float_tie     : the original network's own float32 outputs for its two best
                    actions are equal up to float32 rounding (a few units in the
                    last place). The network then picks the first such action by
                    index, so ANY recomputation in different precision or order
                    may legitimately pick the other one.
    rare_state    : at least one feature lies outside the range seen in the
                    decompilation states, so the program is extrapolating.
    close_call    : the original policy itself was nearly undecided: the gap
                    between its best and second-best output is in the lowest
                    10% of gaps over all test steps.
    switch_moment : the original policy changes its action within 2 steps
                    before or after this step.
    other         : none of the above.

For each program we report how its disagreements split over the categories
and compare that with how common each category is over all test steps
(enrichment = share of disagreements / share of all steps). Enrichment well
above 1 means errors concentrate in that kind of situation.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

CATEGORIES = ("float_tie", "rare_state", "close_call", "switch_moment", "other")
FLOAT_TIE_ULPS = 4


def float32_ties(scores32: np.ndarray, ulps: int = FLOAT_TIE_ULPS) -> np.ndarray:
    """True where the best two float32 outputs are within `ulps` float32 spacings."""
    s = np.asarray(scores32, dtype=np.float32)
    top2 = np.sort(s, axis=1)[:, -2:]
    spacing = np.spacing(np.abs(top2).max(axis=1)).astype(np.float64)
    return (top2[:, 1].astype(np.float64) - top2[:, 0].astype(np.float64)) <= ulps * spacing


def output_gaps(logits: np.ndarray) -> np.ndarray:
    """Best minus second-best output per row (logits for PPO, Q-values for DQN)."""
    top2 = np.sort(logits, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def switch_mask(actions: Sequence[int], window: int = 2) -> np.ndarray:
    """True where the action changes within `window` steps of this step."""
    a = np.asarray(actions)
    n = len(a)
    mask = np.zeros(n, dtype=bool)
    for lag in range(1, window + 1):
        diff = a[lag:] != a[:-lag] if n > lag else np.zeros(0, dtype=bool)
        mask[lag:] |= diff    # changed in the last `lag` steps
        mask[:-lag] |= diff   # will change in the next `lag` steps
    return mask


def categorise(states: np.ndarray, gaps: np.ndarray, switch: np.ndarray,
               ref_low: np.ndarray, ref_high: np.ndarray, gap_threshold: float,
               ties: np.ndarray = None) -> np.ndarray:
    """One category label per step, first matching rule wins."""
    rare = np.any((states < ref_low) | (states > ref_high), axis=1)
    close = gaps <= gap_threshold
    labels = np.full(len(states), "other", dtype=object)
    labels[switch] = "switch_moment"
    labels[close] = "close_call"
    labels[rare] = "rare_state"
    if ties is not None:
        labels[np.asarray(ties, dtype=bool)] = "float_tie"
    return labels


def disagreement_profile(labels: np.ndarray, disagree: np.ndarray) -> Dict:
    """Category counts among disagreements, base rates over all steps, enrichment."""
    n_all, n_dis = len(labels), int(disagree.sum())
    out = {"steps": n_all, "disagreements": n_dis, "categories": {}}
    for c in CATEGORIES:
        in_c = labels == c
        base = float(in_c.mean()) if n_all else 0.0
        count = int((in_c & disagree).sum())
        share = count / n_dis if n_dis else 0.0
        out["categories"][c] = {
            "disagreements": count,
            "share_of_disagreements_pct": round(100.0 * share, 2),
            "share_of_all_steps_pct": round(100.0 * base, 2),
            "enrichment": round(share / base, 2) if base > 0 and n_dis else None,
            # how often a program is wrong when it is in this kind of situation
            "error_rate_in_category_pct": round(100.0 * count / in_c.sum(), 3) if in_c.sum() else None,
        }
    return out


def program_disagreements(program: Callable, episodes: List, labels_per_episode: List[np.ndarray]) -> Dict:
    """Run a program on the original's recorded states and profile its disagreements."""
    labels, disagree = [], []
    for (states, actions, _ret, _trunc), lab in zip(episodes, labels_per_episode):
        pred = np.array([int(program(s)) for s in states])
        disagree.append(pred != np.asarray(actions))
        labels.append(lab)
    return disagreement_profile(np.concatenate(labels), np.concatenate(disagree))
