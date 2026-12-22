"""Turn a fitted model into an exact, integer-valued ensemble on a finite grid.

Trees only compare features with thresholds, so each feature's domain splits into
finitely many cells on which the model is constant. Cell ``c`` of feature ``f`` is
``(upper[c-1], upper[c]]``; after normalisation ``x <= t_k`` is exactly ``cell <= k``.

A tree is a nested tuple ``(feature, k, left, right)`` with an int at each leaf.
Leaf values are fixed-point numbers with 40 fractional bits.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass

import numpy as np

SCALE = 1 << 40


class UnsupportedModel(ValueError):
    """The model uses something whose semantics treeproof does not reproduce."""


@dataclass
class Ensemble:
    names: list
    kinds: list      # per feature: "int", "f32" or "f64"
    lows: list       # smallest value in the domain
    uppers: list     # per feature: increasing cell upper ends, last one = domain maximum
    trees: list
    base: int
    raw_score: object = None   # callable: 2-D array -> scores of the original model

    @property
    def n_features(self):
        return len(self.names)

    def index(self, feature):
        if isinstance(feature, str):
            return self.names.index(feature)
        return int(feature)

    def cell(self, f, value):
        v = float(np.float32(value)) if self.kinds[f] == "f32" else float(value)
        if self.kinds[f] == "int" and v != math.floor(v):
            raise ValueError(f"{self.names[f]} is integer-valued, got {value}")
        if not self.lows[f] <= v <= self.uppers[f][-1]:
            raise ValueError(f"{self.names[f]}={value} is outside the domain "
                             f"[{self.lows[f]}, {self.uppers[f][-1]}]")
        return bisect.bisect_left(self.uppers[f], v)

    def cell_low(self, f, c):
        return self.lows[f] if c == 0 else _next(self.uppers[f][c - 1], self.kinds[f])

    def score_cells(self, cells):
        total = self.base
        for t in self.trees:
            while type(t) is tuple:
                t = t[2] if cells[t[0]] <= t[1] else t[3]
            total += t
        return total

    def score(self, x):
        """Exact fixed-point score of one row, returned as a float."""
        return self.score_cells([self.cell(f, v) for f, v in enumerate(x)]) / SCALE


def _next(v, kind):
    if kind == "int":
        return v + 1.0
    if kind == "f32":
        return float(np.nextafter(np.float32(v), np.float32(np.inf)))
    return math.nextafter(v, math.inf)


def _round_down(t, kind):
    """Largest representable domain value <= t."""
    if kind == "int":
        return float(math.floor(t))
    if kind == "f32":
        r = np.float32(t)
        if float(r) > t:
            r = np.nextafter(r, np.float32(-np.inf))
        return float(r)
    return float(t)


# Readers return (trees, single_precision, scorer). A raw tree is
# (feature, threshold, strict, left, right) or a float; strict means "x < t".

def _read_sklearn(model):
    from sklearn import ensemble, tree
    boosting = isinstance(model, (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor))
    single = isinstance(model, (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor))
    forest = isinstance(model, (ensemble.RandomForestClassifier, ensemble.RandomForestRegressor,
                                ensemble.ExtraTreesClassifier, ensemble.ExtraTreesRegressor))
    if not (boosting or single or forest):
        raise UnsupportedModel(f"unsupported model type: {type(model).__name__}")
    classifier = hasattr(model, "classes_")
    if classifier and len(model.classes_) != 2:
        raise UnsupportedModel("only binary classifiers are supported")
    if getattr(model, "n_outputs_", 1) != 1:
        raise UnsupportedModel("multi-output models are not supported")
    estimators = [model] if single else list(np.ravel(model.estimators_))
    weight = model.learning_rate if boosting else 1.0 / len(estimators)

    def leaf(t, i):
        v = t.value[i, 0]
        return weight * float(v[1] / v.sum() if classifier and not boosting else v[0])

    def walk(t, i):
        if t.children_left[i] == -1:
            return leaf(t, i)
        return (int(t.feature[i]), float(t.threshold[i]), False,
                walk(t, t.children_left[i]), walk(t, t.children_right[i]))

    if boosting and classifier:
        scorer = model.decision_function
    elif classifier:
        def scorer(X):
            return model.predict_proba(X)[:, 1]
    else:
        scorer = model.predict
    return [walk(e.tree_, 0) for e in estimators], True, scorer


def _read_xgboost(model):
    import xgboost as xgb
    booster = model if isinstance(model, xgb.Booster) else model.get_booster()
    learner = json.loads(booster.save_raw("json").decode())["learner"]
    if learner["gradient_booster"]["name"] != "gbtree":
        raise UnsupportedModel("only the gbtree booster is supported")
    if int(learner["learner_model_param"].get("num_class", 0)) > 1:
        raise UnsupportedModel("only single-output models are supported")
    if getattr(model, "best_iteration", None) is not None if booster.attr("best_iteration") else False:
        raise UnsupportedModel("early-stopped model: slice the booster to best_iteration first")

    def convert(t):
        if any(t["split_type"]):
            raise UnsupportedModel("categorical splits are not supported")

        def walk(i):
            if t["left_children"][i] == -1:
                return float(np.float32(t["split_conditions"][i]))
            return (t["split_indices"][i], float(np.float32(t["split_conditions"][i])), True,
                    walk(t["left_children"][i]), walk(t["right_children"][i]))
        return walk(0)

    names = booster.feature_names

    def scorer(X):
        return booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32), feature_names=names),
                               output_margin=True)
    trees = learner["gradient_booster"]["model"]["trees"]
    return [convert(t) for t in trees], True, scorer


def _read_lightgbm(model):
    import lightgbm as lgb
    booster = model if isinstance(model, lgb.Booster) else model.booster_
    dump = booster.dump_model()
    if dump["num_tree_per_iteration"] != 1:
        raise UnsupportedModel("only single-output models are supported")
    if dump.get("average_output"):
        raise UnsupportedModel("LightGBM random-forest mode is not supported")

    def walk(n):
        if "leaf_value" in n:
            return float(n["leaf_value"])
        if n["decision_type"] != "<=":
            raise UnsupportedModel("categorical splits are not supported")
        if n["missing_type"] == "Zero":
            raise UnsupportedModel("zero_as_missing is not supported")
        return (n["split_feature"], float(n["threshold"]), False,
                walk(n["left_child"]), walk(n["right_child"]))

    def scorer(X):
        return booster.predict(np.asarray(X, dtype=float), raw_score=True)
    return [walk(t["tree_structure"]) for t in dump["tree_info"]], False, scorer


def load(model, X, *, bounds=None, integer=None, names=None):
    """Read a fitted binary classifier or regressor.

    ``X`` (array or DataFrame) sets the domain: each feature ranges over its observed
    min-max, and is integer-valued if every observed value is. Override either with
    ``bounds={feature: (lo, hi)}`` and ``integer={feature: bool}``. The parsed ensemble
    is compared with the original model on ``X`` and rejected if they disagree.
    """
    if names is None:
        names = [str(c) for c in X.columns] if hasattr(X, "columns") else \
                [f"x{i}" for i in range(np.shape(X)[1])]
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not len(X):
        raise ValueError("X must be a non-empty 2-D table")
    if not np.isfinite(X).all():
        raise UnsupportedModel("missing or infinite values are not supported")

    module = type(model).__module__.split(".")[0]
    reader = {"sklearn": _read_sklearn, "xgboost": _read_xgboost, "lightgbm": _read_lightgbm}.get(module)
    if reader is None:
        raise UnsupportedModel(f"unsupported model type: {type(model).__name__}")
    raw, single, scorer = reader(model)

    def lookup(options):
        return {(names.index(k) if isinstance(k, str) else k): v for k, v in (options or {}).items()}
    bounds, integer = lookup(bounds), lookup(integer)
    kinds, lows, highs = [], [], []
    for f in range(X.shape[1]):
        col = X[:, f]
        lo, hi = bounds.get(f, (col.min(), col.max()))
        is_int = integer.get(f, bool((col == np.floor(col)).all() and lo == math.floor(lo)
                                     and hi == math.floor(hi)))
        if is_int and max(abs(lo), abs(hi)) > (2**24 if single else 2**53):
            raise UnsupportedModel(f"{names[f]}: integers this large are not exact in the model's precision")
        kind = "int" if is_int else ("f32" if single else "f64")
        if is_int:
            lo, hi = math.ceil(lo), math.floor(hi)
        elif single:
            lo, hi = np.float32(lo), np.float32(hi)
        if lo > hi:
            raise ValueError(f"{names[f]}: empty domain")
        kinds.append(kind); lows.append(float(lo)); highs.append(float(hi))

    def cut(node):
        """Largest domain value that goes left."""
        f, t, strict = node[:3]
        if strict:
            t = math.nextafter(t, -math.inf)
        return _round_down(t, kinds[f])

    cuts = [set() for _ in names]

    def collect(node):
        if type(node) is tuple:
            c = cut(node)
            if lows[node[0]] <= c < highs[node[0]]:
                cuts[node[0]].add(c)
            collect(node[3]); collect(node[4])
    for t in raw:
        collect(t)
    uppers = [sorted(c) + [h] for c, h in zip(cuts, highs)]
    position = [{v: i for i, v in enumerate(u)} for u in uppers]

    def compile_(node):
        if type(node) is not tuple:
            return round(node * SCALE)
        f, c = node[0], cut(node)
        if c < lows[f]:
            return compile_(node[4])
        if c >= highs[f]:
            return compile_(node[3])
        return (f, position[f][c], compile_(node[3]), compile_(node[4]))

    ens = Ensemble(names, kinds, lows, uppers, [compile_(t) for t in raw], 0, scorer)
    inside = [i for i, r in enumerate(X) if all(lo <= v <= hi for v, lo, hi in zip(r, lows, highs))][:500]
    if inside:
        ours = np.array([ens.score(X[i]) for i in inside])
        theirs = np.asarray(scorer(X[inside]), dtype=float)
        base = float(np.median(theirs - ours))
        ens.base = round(base * SCALE)
        error = np.abs(ours + base - theirs).max()
        if error > 1e-5 * max(1.0, np.abs(theirs).max()):
            raise UnsupportedModel(f"parsed model disagrees with the original by {error:.2g}")
    return ens
