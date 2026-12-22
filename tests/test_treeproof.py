import copy
import itertools
import json
import subprocess
import sys

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

import treeproof as tp

lgb = pytest.importorskip("lightgbm")
xgb = pytest.importorskip("xgboost")


def data(seed, n=300):
    r = np.random.default_rng(seed)
    X = np.column_stack([r.integers(0, 7, n), r.normal(size=n), r.integers(0, 5, n)]).astype(float)
    z = 0.5 * X[:, 0] - X[:, 1] + 0.8 * np.sin(2 * X[:, 0]) * (X[:, 2] > 2) - 1.5
    return X, (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)


MODELS = {
    "sklearn": lambda s: GradientBoostingClassifier(n_estimators=6, max_depth=2, random_state=s),
    "forest": lambda s: RandomForestClassifier(n_estimators=4, max_depth=3, random_state=s),
    "xgboost": lambda s: xgb.XGBClassifier(n_estimators=6, max_depth=2, random_state=s, n_jobs=1),
    "lightgbm": lambda s: lgb.LGBMClassifier(n_estimators=6, max_depth=2, random_state=s, verbose=-1, n_jobs=1),
}
CASES = [(m, s) for m in MODELS for s in range(4)]
# The same questions with blanks: seen in training, or only allowed when asking.
CASES += [(m + how, s) for m in ("forest", "xgboost", "lightgbm") for how in ("+nan", "+late") for s in range(3)]
CASES = [c for c in CASES if not c[0].startswith("forest+late")]    # scikit-learn refuses unseen blanks


def fitted(kind, seed):
    X, y = data(seed)
    kind, _, how = kind.partition("+")
    holes = X.copy()
    r = np.random.default_rng(seed)
    holes[(r.random(X.shape) < (0.15 + 0.3 * y[:, None])) & [True, True, False]] = np.nan
    if how == "nan":
        X = holes
    model = MODELS[kind](seed).fit(X, y)
    return tp.load(model, X, missing={0: True, 1: True} if how == "late" else None), (holes if how else X)


def table(ens):
    shape = [len(u) for u in ens.uppers]
    out = np.empty(shape, dtype=np.int64)
    for cells in itertools.product(*map(range, shape)):
        out[cells] = ens.score_cells(cells)
    return out


@pytest.mark.parametrize("kind,seed", CASES)
def test_cells_match_original_model(kind, seed):
    """Every grid cell's two end points get the original model's score."""
    ens, _ = fitted(kind, seed)
    rows, ours = [], []
    for cells in itertools.product(*(range(len(u)) for u in ens.uppers)):
        for end in (ens.cell_low, lambda f, c: ens.uppers[f][c]):
            rows.append([end(f, c) for f, c in enumerate(cells)])
            ours.append(ens.score_cells(cells) / tp.model.SCALE)
    np.testing.assert_allclose(ens.raw_score(np.array(rows)), ours, atol=2e-6)


@pytest.mark.parametrize("kind,seed", CASES)
def test_monotone_agrees_with_brute_force(kind, seed):
    ens, _ = fitted(kind, seed)
    F = table(ens)
    for j, direction in itertools.product(range(3), ("increasing", "decreasing")):
        G = np.moveaxis(F if direction == "increasing" else -F, j, 0)[:ens.last(j) + 1]
        worst = max(int((G[a] - G[b]).max()) for a in range(len(G)) for b in range(a, len(G)))
        r = tp.check_monotone(ens, j, direction, maximize=True)
        assert r.worst == worst / tp.model.SCALE
        assert r.bound >= r.worst
        assert r.status == ("violated" if worst > 1e-6 * tp.model.SCALE else "proved")
        if r.status == "proved":
            tp.check_certificate(json.loads(json.dumps(r.certificate)), ens)
        else:
            a, b = r.witness
            assert a[j] < b[j]
            np.testing.assert_array_equal(np.delete(a, j), np.delete(b, j))
            drop = np.subtract(*ens.raw_score(np.array([a, b])).astype(float))
            assert (drop if direction == "increasing" else -drop) == pytest.approx(r.worst, abs=2e-6)


@pytest.mark.parametrize("kind,seed", CASES)
def test_recourse_agrees_with_brute_force(kind, seed):
    ens, X = fitted(kind, seed)
    F = table(ens)
    scores = np.array([ens.score(x) for x in X])
    for i, q in itertools.product(np.argsort(-scores)[[0, 20, 60]], (0.0, 0.05, 0.4)):
        threshold = np.quantile(scores, q) - (1e-3 if q == 0 else -1e-6)
        x = X[i].copy()
        actions = {0: {"direction": "decrease", "cost": 1.0}, 1: {"cost": 2.5}}
        actions = {f: a for f, a in actions.items() if not np.isnan(x[f])}
        home = [ens.cell(f, v) for f, v in enumerate(x)]
        x = [float(np.float32(v)) if ens.kinds[f] == "f32" else v for f, v in enumerate(x)]
        best = np.inf
        for a, b in itertools.product(range(home[0] + 1) if 0 in actions else [home[0]],
                                      range(ens.last(1) + 1) if 1 in actions else [home[1]]):
            if F[a, b, home[2]] / tp.model.SCALE > threshold - 1e-10:
                continue
            cost = 0.0 if a == home[0] else x[0] - ens.uppers[0][a]
            if b != home[1]:
                cost += 2.5 * abs((ens.cell_low(1, b) if b > home[1] else ens.uppers[1][b]) - x[1])
            best = min(best, cost)
        r = tp.find_recourse(ens, X[i], threshold, actions)
        tp.check_certificate(json.loads(json.dumps(r.certificate)), ens)
        if np.isinf(best):
            assert r.status == "impossible"
        else:
            assert r.status == "optimal" and r.cost == pytest.approx(best)
            assert ens.raw_score(np.array([r.point]))[0] <= threshold + 2e-6
            assert r.point[2] == x[2] and not r.point[0] > x[0]
            np.testing.assert_array_equal(np.isnan(r.point), np.isnan(x))


@pytest.fixture(scope="module")
def proved():
    # Not monotone, so proving the smallest true tolerance needs real case analysis.
    X, y = data(1)
    ens = tp.load(GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=0).fit(X, y), X)
    worst = tp.check_monotone(ens, 0, maximize=True).worst
    r = tp.check_monotone(ens, 0, tol=worst + 1e-4)
    assert r.status == "proved"
    return ens, r.certificate


def test_forged_certificates_are_rejected(proved):
    ens, cert = proved
    assert "never lowers" in tp.check_certificate(cert, ens)
    assert any(cert["proof"]), "need a proof with at least one split"

    def forged(change):
        c = copy.deepcopy(cert)
        change(c)
        with pytest.raises(tp.CertificateError):
            tp.check_certificate(c)

    forged(lambda c: c.update(proof=[None]))                  # skips the case analysis
    forged(lambda c: c.update(sign=-1))                       # claims the opposite
    forged(lambda c: c.update(feature=1))                     # claims it of another feature
    forged(lambda c: c["proof"].__setitem__(0, [0, 0, 0, 0])) # circular argument
    forged(lambda c: c["proof"][0].__setitem__(1, 10**6))     # cut outside the box
    forged(lambda c: c.pop("trees"))
    other = copy.deepcopy(cert)
    other["trees"][0] = 0
    with pytest.raises(tp.CertificateError, match="different model"):
        tp.check_certificate(other, ens)


def test_forged_recourse_cost_is_rejected():
    ens, X = fitted("xgboost", 0)
    scores = [ens.score(x) for x in X]
    r = tp.find_recourse(ens, X[int(np.argmax(scores))], float(np.median(scores)), {0: {}, 1: {}})
    assert r.status == "optimal" and r.cost > 0
    for change in ({"cost": r.cost / 2}, {"point": None, "cost": None}, {"point": r.certificate["home"]}):
        with pytest.raises(tp.CertificateError):
            tp.check_certificate({**r.certificate, **change})


def test_checker_command_line(proved, tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(proved[1]))
    run = [sys.executable, "-m", "treeproof", str(path)]
    env = {"PYTHONPATH": "src"}
    assert subprocess.run(run, capture_output=True, text=True, env=env).stdout.startswith("VALID")
    path.write_text(json.dumps({**proved[1], "proof": [None]}))
    assert subprocess.run(run, capture_output=True, text=True, env=env).returncode != 0


def test_timeout_reports_unknown_with_valid_bound():
    X, y = data(3, 1500)
    ens = tp.load(GradientBoostingClassifier(n_estimators=60, max_depth=4, random_state=0).fit(X, y), X)
    r = tp.check_monotone(ens, 0, maximize=True, time_limit=0)
    assert r.status == "unknown" and r.certificate is None
    assert r.bound >= tp.check_monotone(ens, 0, maximize=True, time_limit=5).worst


def test_unsupported_inputs_are_refused():
    X, y = data(0)
    with pytest.raises(tp.UnsupportedModel):
        tp.load(GradientBoostingClassifier(n_estimators=2).fit(X, y + (X[:, 0] > 4)), X)
    model = MODELS["xgboost"](0).fit(X, y)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(tp.UnsupportedModel):
        tp.load(model, bad)
    with pytest.raises(tp.UnsupportedModel, match="-999"):
        tp.load(xgb.XGBClassifier(n_estimators=2, missing=-999).fit(X, y), X)
    with pytest.raises(tp.UnsupportedModel, match="cannot score"):
        tp.load(MODELS["sklearn"](0).fit(X, y), X, missing={0: True})
    with pytest.raises(tp.UnsupportedModel):
        tp.load(object(), X)


def test_missing_values_are_part_of_the_claim():
    """Forgetting the blanks, or inventing a rule for them, must not pass."""
    ens, X = fitted("xgboost+nan", 0)
    assert ens.missing == [True, True, False]
    worst = tp.check_monotone(ens, 0, maximize=True).worst
    cert = tp.check_monotone(ens, 0, tol=worst + 1e-4).certificate
    assert "covers missing x1" in tp.check_certificate(cert, ens)
    with pytest.raises(tp.CertificateError):
        tp.check_certificate({**cert, "missing": [False, False, False]}, ens)
    blank = next(x for x in X if np.isnan(x[1]))
    with pytest.raises(ValueError, match="missing"):
        tp.find_recourse(ens, blank, 0.0, {1: {}})


def test_version_1_certificates_still_check():
    ens, _ = fitted("xgboost", 1)
    worst = tp.check_monotone(ens, 0, maximize=True).worst
    cert = dict(tp.check_monotone(ens, 0, tol=worst + 1e-4).certificate, format="treeproof/1")
    del cert["missing"]
    tp.check_certificate(cert, ens)
