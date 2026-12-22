"""Audit credit models trained on the German Credit data (UCI, 1,000 real applicants).

    pip install -e ".[test]" && python examples/german_credit.py
"""
import csv
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import treeproof as tp

HERE = Path(__file__).parent
# Ordinal codes run from riskiest to safest where the field has a natural order.
CHECKING = {"A11": 0, "A12": 1, "A13": 2, "A14": 3}
SAVINGS = {"A61": 0, "A62": 1, "A63": 2, "A64": 3, "A65": 4}
EMPLOYMENT = {"A71": 0, "A72": 1, "A73": 2, "A74": 3, "A75": 4}
NAMES = ["checking", "months", "amount", "savings", "employment", "instalment_rate", "age", "existing_loans"]


def read(blank_savings=False):
    """A65 means "unknown / no savings account". Coded as the top level here, or left blank."""
    rows = list(csv.reader(open(HERE / "data" / "german.csv")))
    X = [[CHECKING[r[0]], int(r[1]), int(r[4]), SAVINGS[r[5]], EMPLOYMENT[r[6]], int(r[7]), int(r[12]), int(r[15])]
         for r in rows]
    X = np.array(X, dtype=float)
    if blank_savings:
        X[X[:, 3] == SAVINGS["A65"], 3] = np.nan
    return X, np.array([int(r[20] == "2") for r in rows])   # 1 = bad loan


# What a credit officer would expect of the risk score.
CLAIMS = [("months", "increasing"), ("amount", "increasing"), ("instalment_rate", "increasing"),
          ("employment", "decreasing"), ("savings", "decreasing")]


def main(limit=8):
    signs = [dict(CLAIMS).get(n) for n in NAMES]
    mono = [{"increasing": 1, "decreasing": -1, None: 0}[s] for s in signs]
    common = dict(learning_rate=0.05, max_depth=3, random_state=0)
    models = {
        "sklearn GBM": GradientBoostingClassifier(n_estimators=100, **common),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, n_jobs=1, **common),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1, **common),
        "XGBoost, constrained": xgb.XGBClassifier(n_estimators=100, n_jobs=1, monotone_constraints=tuple(mono), **common),
        "LightGBM, constrained": lgb.LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1, monotone_constraints=mono, **common),
    }
    models["XGBoost, savings blank"] = clone(models["XGBoost"])
    models["XGBoost, constrained, savings blank"] = clone(models["XGBoost, constrained"])
    report = []
    for name, model in models.items():
        X, y = read(blank_savings="blank" in name)
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        model.fit(Xa, ya)
        auc = roc_auc_score(yb, model.predict_proba(Xb)[:, 1])
        ens = tp.load(model, X, names=NAMES)
        print(f"\n{name}: AUC {auc:.3f}")
        for feature, direction in CLAIMS:
            r = tp.check_monotone(ens, feature, direction, maximize=True, time_limit=limit)
            seen = observed(ens, X, ens.index(feature), direction)
            check = ""
            if r.certificate:
                t = time.perf_counter()
                tp.check_certificate(json.loads(json.dumps(r.certificate)), ens)
                check = f", certificate checked in {time.perf_counter() - t:.2f}s"
            print(f"  {feature:16s}{direction:11s}{r.status:9s} worst {r.worst:.3f}  certified bound {r.bound:.3f}  "
                  f"found by testing the data {seen:.3f}  [{r.nodes} nodes, {r.seconds:.1f}s{check}]", flush=True)
            report.append(dict(model=name, auc=auc, feature=feature, direction=direction, status=r.status,
                               worst=r.worst, bound=r.bound, data_only=seen, nodes=r.nodes, seconds=r.seconds,
                               witness=r.witness and [[None if v != v else v for v in x] for x in r.witness]))
        if name == "XGBoost, constrained":
            recourse(ens, X)
    (HERE / "german_credit_results.json").write_text(json.dumps(report, indent=1))


def observed(ens, X, j, direction):
    """Usual practice: vary the feature for every real applicant and look for a violation."""
    X = X[~np.isnan(X[:, j])]
    values = np.array(ens.uppers[j][:ens.last(j) + 1])
    grid = np.repeat(X, len(values), axis=0)
    grid[:, j] = np.tile(values, len(X))
    s = np.asarray(ens.raw_score(grid), dtype=float).reshape(len(X), -1)
    s = s if direction == "increasing" else -s
    return float((np.maximum.accumulate(s, axis=1) - s).max())


def recourse(ens, X):
    scores = np.array([ens.score(x) for x in X])
    cutoff = float(np.quantile(scores, 0.7))
    actions = {"months": {"cost": 1 / 6}, "amount": {"direction": "decrease", "cost": 1 / 500},
               "savings": {"direction": "increase", "cost": 2}}
    out = [tp.find_recourse(ens, X[i], cutoff, actions) for i in np.flatnonzero(scores > cutoff)]
    for r in out:
        tp.check_certificate(r.certificate, ens)
    done = [r for r in out if r.status == "optimal"]
    print(f"  recourse for {len(out)} declined applicants: {len(done)} have a cheapest action, "
          f"{sum(r.status == 'impossible' for r in out)} provably have none; all certificates checked; "
          f"slowest {max(r.seconds for r in out):.2f}s")
    print("  example:", done[len(done) // 2].changes)


if __name__ == "__main__":
    main()
