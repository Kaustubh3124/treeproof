"""How far does the exact search go? German Credit, unconstrained XGBoost, 10 s per question."""
import sys
from concurrent.futures import ProcessPoolExecutor

import xgboost as xgb

import treeproof as tp
from german_credit import CLAIMS, NAMES, read


def run(size):
    trees, depth = size
    X, y = read()
    model = xgb.XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=0.05, random_state=0, n_jobs=1).fit(X, y)
    ens = tp.load(model, X, names=NAMES)
    rs = [tp.check_monotone(ens, f, d, maximize=True, time_limit=10) for f, d in CLAIMS]
    exact = sum(r.bound - r.worst < 1e-6 for r in rs)
    gap = max((r.bound - r.worst) / r.bound for r in rs)
    return f"{trees:4d} trees, depth {depth}: {exact}/{len(rs)} solved exactly, widest gap {gap:.0%}, slowest {max(r.seconds for r in rs):.1f}s"


if __name__ == "__main__":
    sizes = [(100, 3), (300, 3), (100, 4), (300, 4), (100, 6)]
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(run, sizes):
            print(line, flush=True)
