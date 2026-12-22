"""Exact best-first branch and bound over boxes of grid cells.

Both questions reduce to one object: a sum of piecewise-constant functions, each given
by a partition of the grid into boxes. For monotonicity of feature j, a point is
(x with x_j = a, b) with a <= b, and each tree contributes one box per pair of leaves
that x(a) and x(b) can reach together. On any box, summing each tree's largest
reachable value bounds the total; when no tree has a choice left the bound is exact.
"""
from __future__ import annotations

import heapq
import json
import time
from dataclasses import dataclass, field

import numpy as np

from .model import SCALE


@dataclass
class MonotoneResult:
    status: str               # "proved", "violated" or "unknown"
    feature: str
    direction: str
    worst: float              # largest violation found (0 if none)
    bound: float              # certified upper limit on any violation
    witness: tuple | None     # (x_low, x_high): two rows that differ only in the feature
    nodes: int
    seconds: float
    certificate: dict | None = field(default=None, repr=False)

    def save(self, path):
        _save(self.certificate, path)


@dataclass
class RecourseResult:
    status: str               # "optimal", "impossible" or "unknown"
    point: list | None
    changes: dict             # {feature: (old, new)}
    cost: float | None
    lower_bound: float        # no cheaper action exists
    nodes: int
    seconds: float
    certificate: dict | None = field(default=None, repr=False)

    def save(self, path):
        _save(self.certificate, path)


def _save(cert, path):
    if cert is None:
        raise ValueError("this result has no certificate")
    with open(path, "w") as fh:
        json.dump(cert, fh, separators=(",", ":"))


def _leaves(tree, tops):
    """(lo, hi, value) for each reachable leaf, in inclusive cell indices."""
    out, stack = [], [(tree, [0] * len(tops), list(tops))]
    while stack:
        t, lo, hi = stack.pop()
        if type(t) is not tuple:
            out.append((lo, hi, t))
            continue
        f, k, left, right = t
        if lo[f] <= k:
            h = hi.copy(); h[f] = min(h[f], k)
            stack.append((left, lo, h))
        if hi[f] > k:
            l = lo.copy(); l[f] = max(l[f], k + 1)
            stack.append((right, l, hi))
    return out


class _Boxes:
    """Per-tree partitions stacked into flat arrays, grouped by tree."""

    def __init__(self, groups, dims, pair=None):
        rows = [r for g in groups for r in g]
        self.lo = np.array([r[0] for r in rows], dtype=np.int32).reshape(-1, dims)
        self.hi = np.array([r[1] for r in rows], dtype=np.int32).reshape(-1, dims)
        self.val = np.array([r[2] for r in rows], dtype=np.int64)
        self.tree = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        self.pair = pair
        biggest = sum(max((abs(r[2]) for r in g), default=0) for g in groups)
        if biggest >= 1 << 62:
            raise OverflowError("scores are too large for exact 64-bit arithmetic")

    def restrict(self, active, lo, hi):
        l, h = np.maximum(self.lo[active], lo), np.minimum(self.hi[active], hi)
        keep = (l <= h).all(axis=1)
        if self.pair:
            a, b = self.pair
            keep &= l[:, a] <= h[:, b]
        return active[keep]

    def bound(self, active):
        """Per-tree maxima (they sum to the bound), group starts and spreads."""
        if not len(active):
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        tree, val = self.tree[active], self.val[active]
        starts = np.flatnonzero(np.r_[True, tree[1:] != tree[:-1]])
        top = np.maximum.reduceat(val, starts)
        return top, starts, top - np.minimum.reduceat(val, starts)

    def branch(self, active, lo, hi, top, starts, spread):
        """Cut (dim, k) that isolates the most optimistic boxes, or None if exact."""
        counts = np.diff(np.r_[starts, len(active)])
        best = active[self.val[active] == np.repeat(top, counts)]
        weight = np.repeat(spread, counts)[self.val[active] == np.repeat(top, counts)] + 1.0
        found = {}
        for faces, inside in ((self.lo[best] - 1, self.lo[best] > lo), (self.hi[best], self.hi[best] < hi)):
            r, d = np.nonzero(inside)
            for dim, k, w in zip(d.tolist(), faces[r, d].tolist(), weight[r].tolist()):
                found[dim, k] = found.get((dim, k), 0.0) + w
        return max(found, key=lambda c: (found[c], c)) if found else None

    def greedy(self, active, lo, hi, top, starts):
        """Follow the most valuable trees first to get a good feasible corner."""
        lo, hi = lo.copy(), hi.copy()
        ends = np.r_[starts[1:], len(active)]
        for g in np.argsort(-top, kind="stable"):
            idx = self.restrict(active[starts[g]:ends[g]], lo, hi)
            i = idx[np.argmax(self.val[idx])]
            lo, hi = np.maximum(lo, self.lo[i]), np.minimum(hi, self.hi[i])
            if self.pair:
                a, b = self.pair
                hi[a], lo[b] = min(hi[a], hi[b]), max(lo[a], lo[b])
        return lo


def _nest(ens):
    return [json.loads(json.dumps(t)) for t in ens.trees]


def _split(lo, hi, cut):
    d, k = cut
    left, right = hi.copy(), lo.copy()
    left[d], right[d] = k, k + 1
    return (lo, left), (right, hi)


def check_monotone(ens, feature, direction="increasing", *, tol=1e-6, time_limit=60.0, maximize=False):
    """Prove or refute that raising ``feature`` alone never moves the score the wrong way.

    ``direction="increasing"`` claims the score never falls by more than ``tol``.
    The feature itself is taken to be present; the others may be missing if the domain
    allows it. The search stops at the first violation unless ``maximize`` is set, in which case
    it looks for the largest one.
    """
    if direction not in ("increasing", "decreasing"):
        raise ValueError("direction must be 'increasing' or 'decreasing'")
    start = time.perf_counter()
    j, d = ens.index(feature), ens.n_features
    sign = 1 if direction == "increasing" else -1
    cells = [len(u) for u in ens.uppers]
    tops = [c - 1 for c in cells]
    tops[j] = ens.last(j)               # "raising" a missing value has no meaning
    # Each leaf is rounded by at most half a unit, so a pair difference by at most one.
    slack = len(ens.trees)
    eps = int(tol * SCALE) - slack
    if eps < 0:
        raise ValueError(f"tol must be at least {(slack + 1) / SCALE:.2g} for this model")

    groups = []
    for t in ens.trees:
        leaves = _leaves(t, tops)
        if not any(l[j] > 0 or h[j] < tops[j] for l, h, _ in leaves):
            continue            # the tree never looks at the feature
        L = np.array([x[0] for x in leaves]); H = np.array([x[1] for x in leaves])
        others = [f for f in range(d) if f != j]
        rows = []
        for p, (lo1, hi1, v1) in enumerate(leaves):
            lo, hi = np.maximum(L, lo1), np.minimum(H, hi1)
            ok = (lo[:, others] <= hi[:, others]).all(axis=1) & (lo1[j] <= H[:, j])
            for q in np.flatnonzero(ok):
                l, h = lo[q].tolist(), hi[q].tolist()
                l[j], h[j] = lo1[j], hi1[j]
                rows.append((l + [int(L[q, j])], h + [int(H[q, j])], sign * (v1 - leaves[q][2])))
        groups.append(rows)

    boxes = _Boxes(groups, d + 1, pair=(j, d))

    def value(p):
        row = [int(v) for v in p[:d]]
        low = ens.score_cells(row)
        row[j] = int(p[d])
        return sign * (low - ens.score_cells(row))

    lo = np.zeros(d + 1, dtype=np.int32)
    hi = np.array(tops + [tops[j]], dtype=np.int32)
    proof = [None]                      # None = closed leaf, else [dim, k, left, right]
    active = boxes.restrict(np.arange(len(boxes.val)), lo, hi)
    top, starts, spread = boxes.bound(active)
    heap = [(-int(top.sum()), 0, lo, hi, active, top, starts, spread)]
    best, best_point, nodes, closed = 0, None, 0, 0
    timed_out = False
    while heap:
        if -heap[0][0] <= max(eps, best):
            break
        if best > eps + 2 * slack and not maximize:
            break
        if time.perf_counter() - start > time_limit:
            timed_out = True
            break
        _, nid, lo, hi, active, top, starts, spread = heapq.heappop(heap)
        nodes += 1
        point = boxes.greedy(active, lo, hi, top, starts) if nodes % 16 == 1 else lo
        v = value(point)
        if v > best:
            best, best_point = v, point.copy()
        cut = boxes.branch(active, lo, hi, top, starts, spread)
        if cut is None:                 # the bound is attained everywhere in this box
            closed = max(closed, int(top.sum()))
            continue
        children = []
        for clo, chi in _split(lo, hi, cut):
            cid = len(proof)
            proof.append(None)
            children.append(cid)
            if clo[j] > chi[d]:
                continue                # no a <= b left
            # keep a <= b tight; this only removes infeasible corners
            clo, chi = clo.copy(), chi.copy()
            chi[j], clo[d] = min(chi[j], chi[d]), max(clo[d], clo[j])
            act = boxes.restrict(active, clo, chi)
            b = boxes.bound(act)
            heapq.heappush(heap, (-int(b[0].sum()), cid, clo, chi, act, *b))
        proof[nid] = [int(cut[0]), int(cut[1]), *children]

    remaining = max(-heap[0][0] if heap else 0, closed, best, 0)
    if best > eps + 2 * slack:
        status = "violated"
    elif remaining <= eps and not timed_out:
        status = "proved"
    else:
        status = "unknown"
    witness = None
    if status == "violated":
        x = [ens.uppers[f][int(c)] for f, c in enumerate(best_point[:d])]
        x_low, x_high = x.copy(), x.copy()
        x_low[j] = ens.uppers[j][int(best_point[j])]
        x_high[j] = ens.uppers[j][int(best_point[d])]
        witness = (x_low, x_high)
    cert = None
    if status == "proved":
        cert = {"format": "treeproof/2", "kind": "monotone", "names": ens.names, "cells": cells,
                "missing": ens.missing,
                "trees": _nest(ens), "scale": SCALE, "feature": j, "sign": sign, "eps": eps, "proof": proof}
    return MonotoneResult(status, ens.names[j], direction, best / SCALE, (remaining + slack) / SCALE,
                          witness, nodes, time.perf_counter() - start, cert)


def find_recourse(ens, x, threshold, actions, *, time_limit=60.0):
    """Cheapest change to ``x`` that brings the score to ``threshold`` or below.

    ``actions`` maps each changeable feature to a dict with optional keys
    ``direction`` ("increase", "decrease" or "any"), ``cost`` per unit (default 1),
    ``min`` and ``max``. Features not listed stay fixed. The cost is the weighted sum of
    absolute changes. A value that is missing in ``x`` stays missing. "impossible" means no permitted change reaches the threshold.
    """
    start = time.perf_counter()
    d = ens.n_features
    x = [float(np.float32(v)) if ens.kinds[f] == "f32" else float(v) for f, v in enumerate(x)]
    home = [ens.cell(f, v) for f, v in enumerate(x)]
    actions = {ens.index(k): v for k, v in actions.items()}
    slack = len(ens.trees) + 1
    limit = int(np.floor(threshold * SCALE)) - slack - ens.base

    def target(f, c):
        """Closest value to x[f] inside cell c."""
        if c == home[f]:
            return x[f]
        return ens.cell_low(f, c) if c > home[f] else ens.uppers[f][c]

    lo, hi, costs = home.copy(), home.copy(), []
    for f in range(d):
        a = actions.get(f)
        n = ens.last(f) + 1             # cells of present values
        if a is None:
            costs.append([0.0] * len(ens.uppers[f]))
            continue
        if home[f] == n:
            raise ValueError(f"{ens.names[f]} is missing for this row, so it cannot be an action")
        unit = float(a.get("cost", 1.0))
        way = a.get("direction", "any")
        if unit < 0 or way not in ("increase", "decrease", "any"):
            raise ValueError(f"bad action for {ens.names[f]}: {a}")
        costs.append([unit * abs(target(f, c) - x[f]) for c in range(n)])
        costs[f] += costs[f][-1:] * ens.missing[f]      # unreachable, but the table is complete
        smallest, largest = a.get("min", -np.inf), a.get("max", np.inf)
        if way != "decrease":
            while hi[f] + 1 < n and target(f, hi[f] + 1) <= largest:
                hi[f] += 1
        if way != "increase":
            while lo[f] > 0 and target(f, lo[f] - 1) >= smallest:
                lo[f] -= 1
    root = [lo.copy(), hi.copy()]
    tops = [len(u) - 1 for u in ens.uppers]
    boxes = _Boxes([[(l, h, -v) for l, h, v in _leaves(t, tops)] for t in ens.trees], d)

    def nearest(lo, hi):
        return [min(max(home[f], int(lo[f])), int(hi[f])) for f in range(d)]

    def cost(p):
        return sum(costs[f][c] for f, c in enumerate(p))

    lo, hi = np.array(lo, dtype=np.int32), np.array(hi, dtype=np.int32)
    active = boxes.restrict(np.arange(len(boxes.val)), lo, hi)
    proof, nodes = [None], 0
    heap = [(0.0, 0, lo, hi, active)]
    found, reached, timed_out = None, 0.0, False
    while heap:
        if time.perf_counter() - start > time_limit:
            timed_out = True
            reached = heap[0][0]
            break
        c, nid, lo, hi, active = heapq.heappop(heap)
        reached = c
        nodes += 1
        p = nearest(lo, hi)
        if ens.score_cells(p) - ens.base <= limit:
            found = p                   # cheapest-first order makes this optimal
            break
        cut = boxes.branch(active, lo, hi, *boxes.bound(active))
        if cut is None:
            continue
        children = []
        for clo, chi in _split(lo, hi, cut):
            cid = len(proof)
            proof.append(None)
            children.append(cid)
            act = boxes.restrict(active, clo, chi)
            if -int(boxes.bound(act)[0].sum()) <= limit:
                heapq.heappush(heap, (cost(nearest(clo, chi)), cid, clo, chi, act))
        proof[nid] = [int(cut[0]), int(cut[1]), *children]

    seconds = time.perf_counter() - start
    if timed_out:
        return RecourseResult("unknown", None, {}, None, reached, nodes, seconds)
    cert = {"format": "treeproof/2", "kind": "recourse", "names": ens.names, "cells": [t + 1 for t in tops],
            "missing": ens.missing,
            "trees": _nest(ens), "scale": SCALE, "home": home, "root": root, "limit": limit,
            "costs": costs, "cost": reached if found else None, "point": found, "proof": proof}
    if found is None:
        return RecourseResult("impossible", None, {}, None, float("inf"), nodes, seconds, cert)
    point = [target(f, c) for f, c in enumerate(found)]
    changes = {ens.names[f]: (x[f], point[f]) for f in range(d) if found[f] != home[f]}
    return RecourseResult("optimal", point, changes, reached, reached, nodes, seconds, cert)
