# Changelog

## 0.1.0

First version.

- `check_monotone`: exact proof or counterexample that raising one feature never moves the score the wrong way.
- `find_recourse`: provably cheapest change that brings a score to a threshold, or a proof that none exists.
- Certificates checked by a separate standard-library program: `python -m treeproof certificate.json`.
- Reads scikit-learn (gradient boosting, forests, single trees), XGBoost and LightGBM models.
- Missing values (NaN) in proofs and recourse, following each library's own rule for them.
