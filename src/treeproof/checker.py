"""Independent certificate checker.

Uses only the standard library and shares no code with the search. It walks the proof
tree, which covers the whole domain by construction (each step cuts a box in two), and
recomputes the bound at every leaf in exact integer arithmetic.

Run it on a file:  python -m treeproof certificate.json
This file also runs on its own, without the rest of the package or numpy.
"""
import json
import sys
from fractions import Fraction


class CertificateError(ValueError):
    """The certificate does not establish its claim."""


def _need(ok, message):
    if not ok:
        raise CertificateError(message)


def _is_int(v):
    return type(v) is int


def _check_tree(node, cells):
    stack = [node]
    while stack:
        n = stack.pop()
        if _is_int(n):
            continue
        _need(isinstance(n, (list, tuple)) and len(n) == 4, "malformed tree node")
        f, k = n[0], n[1]
        _need(_is_int(f) and 0 <= f < len(cells), "tree uses an unknown feature")
        _need(_is_int(k) and 0 <= k < cells[f] - 1, "tree threshold out of range")
        stack += [n[2], n[3]]


def _regions(tree, box, feature, sign):
    """Partition of ``box`` into (box, value) for one tree.

    With ``feature`` set, two copies of a row are followed at once: copy 0 reads the
    feature from its own dimension and copy 1 from the extra last dimension.
    """
    out = []
    extra = len(box) - 1

    def go(nodes, box):
        for which, n in enumerate(nodes):
            if _is_int(n):
                continue
            f, k, left, right = n
            dim = extra if which == 1 and f == feature else f
            lo, hi = box[dim]
            for child, (l, h) in ((left, (lo, min(hi, k))), (right, (max(lo, k + 1), hi))):
                if l > h:
                    continue
                b = box[:dim] + ((l, h),) + box[dim + 1:]
                if feature is not None and b[feature][0] > b[extra][1]:
                    continue
                go(nodes[:which] + (child,) + nodes[which + 1:], b)
            return
        out.append((box, sign * (nodes[0] - nodes[1]) if feature is not None else nodes[0]))

    go((tree, tree) if feature is not None else (tree,), box)
    return out


def _meet(regions, dim, lo, hi, feature):
    """Regions that survive restricting one dimension of the current box."""
    out = []
    for box, value in regions:
        l, h = box[dim]
        l, h = max(l, lo), min(h, hi)
        if l > h:
            continue
        b = box[:dim] + ((l, h),) + box[dim + 1:]
        if feature is not None and b[feature][0] > b[-1][1]:
            continue
        out.append((b, value))
    return out


def _score(trees, point):
    total = 0
    for n in trees:
        while not _is_int(n):
            n = n[2] if point[n[0]] <= n[1] else n[3]
        total += n
    return total


def check_certificate(cert, ensemble=None):
    """Return a one-line statement of the proved claim, or raise CertificateError.

    Pass the ``ensemble`` you loaded from your own model to confirm the certificate is
    about that model and not another one.
    """
    if isinstance(cert, str):
        with open(cert) as fh:
            cert = json.load(fh)
    try:
        return _check(cert, ensemble)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise CertificateError(f"malformed certificate: {exc!r}") from exc


def _check(cert, ensemble):
    _need(cert["format"] in ("treeproof/1", "treeproof/2"), "unknown format")
    kind, cells, trees, proof = cert["kind"], cert["cells"], cert["trees"], cert["proof"]
    _need(kind in ("monotone", "recourse"), "unknown claim")
    # missing[f]: the last cell of feature f stands for "no value". Version 1 had none.
    missing = cert["missing"] if cert["format"] == "treeproof/2" else [False] * len(cells)
    _need(all(_is_int(c) and c > 0 for c in cells), "bad grid")
    _need(len(missing) == len(cells) == len(cert["names"]) and
          all(type(m) is bool and c > m for m, c in zip(missing, cells)), "bad grid")
    for t in trees:
        _check_tree(t, cells)
    if ensemble is not None:
        same = json.loads(json.dumps(ensemble.trees)) == trees
        _need(same and [len(u) for u in ensemble.uppers] == cells and ensemble.names == cert["names"]
              and ensemble.missing == missing,
              "the certificate is about a different model")

    if kind == "monotone":
        feature, sign, eps = cert["feature"], cert["sign"], cert["eps"]
        _need(_is_int(feature) and 0 <= feature < len(cells) and sign in (1, -1) and _is_int(eps), "bad claim")
        present = (0, cells[feature] - 1 - missing[feature])
        box = tuple(present if f == feature else (0, c - 1) for f, c in enumerate(cells)) + (present,)

        def leaf_ok(box, regions):
            return sum(max(v for _, v in r) for r in regions) <= eps
    else:
        feature, sign = None, 1
        limit, point, claimed, home = cert["limit"], cert["point"], cert["cost"], cert["home"]
        costs = [[Fraction(c) for c in row] for row in cert["costs"]]
        low, high = cert["root"]
        _need([len(r) for r in costs] == cells and len(low) == len(high) == len(home) == len(cells), "bad claim")
        for f, row in enumerate(costs):
            _need(0 <= low[f] <= home[f] <= high[f] < cells[f] and row[home[f]] == 0, "bad action range")
            blank = cells[f] - 1 if missing[f] else None
            _need(high[f] != blank or low[f] == blank, "values may not become or stop being missing")
            _need(all(row[c] >= row[c + 1] for c in range(home[f])) and
                  all(row[c] <= row[c + 1] for c in range(home[f], cells[f] - 1)),
                  "cost must grow with the size of the change")
        box = tuple(zip(low, high))
        tolerance = Fraction(0)
        if point is not None:
            _need(all(l <= p <= h for p, (l, h) in zip(point, box)), "the action is not permitted")
            _need(_score(trees, point) <= limit, "the action does not reach the threshold")
            total = sum(costs[f][p] for f, p in enumerate(point))
            tolerance = Fraction(1, 10**9) * max(1, total)
            _need(abs(total - Fraction(claimed)) <= tolerance, "wrong cost")

        def leaf_ok(box, regions):
            if sum(min(v for _, v in r) for r in regions) > limit:
                return True
            cheapest = sum(costs[f][min(max(home[f], l), h)] for f, (l, h) in enumerate(box))
            return point is not None and cheapest >= Fraction(claimed) - tolerance

    regions = [_regions(t, box, feature, sign) for t in trees]
    fixed = [r for r in regions if len(r) == 1]
    regions = fixed + [r for r in regions if len(r) > 1]
    stack, seen, leaves = [(0, box, regions)], 0, 0
    while stack:
        i, box, regions = stack.pop()
        seen += 1
        if feature is not None and box[feature][0] > box[-1][1]:
            _need(proof[i] is None, "split of an empty box")
            continue
        step = proof[i]
        if step is None:
            leaves += 1
            _need(leaf_ok(box, regions), f"proof step {i} does not hold")
            continue
        dim, k, a, b = step
        _need(all(map(_is_int, step)) and 0 <= dim < len(box), "malformed proof step")
        _need(i < a < len(proof) and i < b < len(proof), "malformed proof tree")
        lo, hi = box[dim]
        _need(lo <= k < hi, "cut outside the box")
        for child, l, h in ((a, lo, k), (b, k + 1, hi)):
            sub = box[:dim] + ((l, h),) + box[dim + 1:]
            stack.append((child, sub, [_meet(r, dim, l, h, feature) for r in regions]
                          if feature is None or sub[feature][0] <= sub[-1][1] else []))
    size = f"{len(trees)} trees, {leaves} cases checked"
    if kind == "monotone":
        blanks = [n for n, m in zip(cert["names"], missing) if m and n != cert["names"][feature]]
        if blanks:
            size += f"; covers missing {', '.join(blanks)}"
        tol = (eps + len(trees)) / cert["scale"]
        verb = "lowers" if sign == 1 else "raises"
        return f"Raising {cert['names'][feature]} alone never {verb} the score by more than {tol:.2g} ({size})."
    if point is None:
        return f"No permitted action reaches the threshold ({size})."
    return f"No permitted action costs less than {claimed:.6g} ({size})."


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python -m treeproof certificate.json")
    try:
        print("VALID:", check_certificate(sys.argv[1]))
    except (CertificateError, OSError, json.JSONDecodeError) as exc:
        sys.exit(f"INVALID: {exc}")


if __name__ == "__main__":
    main()
