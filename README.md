# treeproof

**Prove things about tree-ensemble credit models, or get a real counterexample.**

A lender wants to know that a longer loan never *lowers* an applicant's risk score, or that a declined applicant was told the cheapest change that would get them approved. The usual check is to try many inputs and see whether anything looks wrong. That can find problems, but it can't show there are none.

treeproof searches every input in the model's domain exactly. Each answer is one of:

- **proved**, with a certificate that a separate program can check
- **violated**, with two applicants who show it
- **unknown**, if time runs out, with a certified limit on how bad a violation could be

It reads scikit-learn, XGBoost and LightGBM models. The only dependency is numpy.

## What it found on real data

Models trained on [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (1,000 real applicants), 100 trees of depth 3. The score is the log-odds of a bad loan.

| "Raising this never lowers risk" (XGBoost) | Worst violation found by sweeping all 1,000 applicants | True worst case |
|---|---|---|
| Loan length | 1.509 | **1.681** |
| Loan amount | 1.902 | **1.919** |
| Instalment rate | 0.212 | **0.361** |

- One counterexample: stretching an applicant's loan from **8 to 72 months**, with nothing else changed, cuts XGBoost's predicted default risk from **16.5% to 3.5%**.
- All 15 claims tested on the three unconstrained models were false, each with a counterexample.
- With monotone constraints on, all 10 claims were proved for XGBoost and LightGBM, and test AUC did not fall (0.779 against 0.774 and 0.777, on one 300-row split).
- Of 300 applicants declined by the constrained XGBoost model, 288 got a provably cheapest route to approval. For the other 12, treeproof proved that no permitted change would work.

**A note on savings.** The data marks 183 applicants' savings as "unknown or none". The models above code that as the top savings level, which is a crude choice. Treating it as missing instead gives the same picture: all 5 claims are still false for plain XGBoost (8 to 72 months now cuts predicted risk from 21.1% to 4.5%), and all 5 are proved for the constrained model, blanks included.

Reproduce it with `python examples/german_credit.py`.

## Use it

```bash
pip install git+https://github.com/Kaustubh3124/treeproof
```

```python
import treeproof as tp

ens = tp.load(model, X)                  # X sets each feature's range

r = tp.check_monotone(ens, "months", "increasing")
r.status                                 # "proved", "violated" or "unknown"
r.witness                                # two rows that differ only in "months"
if r.status == "proved":
    r.save("months.json")

a = tp.find_recourse(ens, applicant, threshold=0.0, actions={
    "amount":  {"direction": "decrease", "cost": 1 / 500},
    "savings": {"direction": "increase", "cost": 2},
})
a.changes                                # the cheapest change that works
```

Check a certificate without trusting the search:

```bash
python -m treeproof months.json
```

`checker.py` is one standard-library file that shares no code with the search and also runs on its own.

### Missing values

If a column of `X` contains NaN, that feature may be missing, and every proof covers applicants with it blank. Each library's own rule for blanks is followed exactly. Use `missing={"savings": True}` to include blanks that `X` doesn't happen to contain.

The feature being tested is always present, because "raising" a blank has no meaning. In recourse, a blank stays blank.

## How it works

1. **Exact grid.** Trees only compare features with thresholds, so the input space splits into finitely many cells where the score is constant. Thresholds are rounded to match each library's own rules (`<` or `<=`, single or double precision). Scores become 64-bit integers, so rounding can't hide a violation.
2. **Paired leaves.** To test one feature, treeproof follows an applicant and a changed copy through each tree together and keeps the pairs of leaves both can reach. Trees that ignore the feature drop out.
3. **Branch and bound.** Adding up each tree's largest reachable value limits the whole ensemble. The search keeps splitting the most promising region until the limit meets a real example or falls below the tolerance.
4. **Certificate.** The splits form a proof. The checker walks it and recomputes every limit in integer arithmetic.

The tests compare every answer with brute-force enumeration on small models from gradient boosting, forests, XGBoost and LightGBM, with and without missing values, and confirm that tampered certificates are rejected.

## Limits

- **Size.** The problem is NP-hard in general. With 10 seconds per question on German Credit, models of 300 trees at depth 3 and 100 trees at depth 6 were solved exactly. At 300 trees of depth 4, one question in five ran out of time, leaving a gap of about 15%. Run `python examples/scaling.py` to see it.
- **What a proof covers.** Every combination of feature values within their ranges, including unrealistic ones, so a counterexample may be an unlikely applicant. Links between features, such as one-hot groups, are not modelled.
- **What you still trust.** The checker verifies the maths about the parsed model. Parsing is tested against the original model, not proved. A claim holds up to a small tolerance (1e-6 by default) to allow for the libraries' own rounding.
- **Not supported.** Categorical splits, multi-class models, missing-value markers other than NaN, and early-stopped XGBoost models. These are refused where they can be detected.
- **Not legal advice.** A monotone model is not automatically a fair or compliant one. German Credit is old and small, and is used here only as a public benchmark.

## Related work

Exact verification of tree ensembles is an established field. See Kantchelian et al. (2016) on evasion of tree ensembles, [Veritas](https://github.com/laudv/veritas) for a fast general verifier, and Ustun et al. (2019) on actionable recourse. treeproof focuses on credit questions, matching each library's number handling, and proofs that can be checked independently.

## Data and licence

Code: MIT. German Credit data: Hans Hofmann, UCI Machine Learning Repository, CC BY 4.0.

Built by Kaustubh Sharma with Claude Code.
