import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(11)
def make(n, mu):                          # P(Y|X) fixed, P(X) moves: pure covariate shift
    X = rng.normal(mu, 1, (n, 2))
    p = 1 / (1 + np.exp(-(2 * X[:, 0] - X[:, 1] ** 2 + 1)))
    return X, (rng.random(n) < p).astype(int)
Xtr, ytr = make(8000, [0, 0]); Xref, yref = make(4000, [0, 0]); Xcur, ycur = make(4000, [0.8, 1.0])
model = LogisticRegression().fit(Xtr, ytr)          # misspecified on purpose: misses the x2^2 term
ok_ref = (model.predict(Xref) == yref).astype(float)
# Domain classifier: reference (0) vs current (1), fitted on unlabelled inputs only.
# For a Gaussian mean shift the true log density ratio is linear in x, so a logistic model suffices.
D = np.vstack([Xref, Xcur]); d = np.r_[np.zeros(len(Xref)), np.ones(len(Xcur))]
p = LogisticRegression().fit(D, d).predict_proba(Xref)[:, 1]
w = p / (1 - p) * len(Xref) / len(Xcur)             # w(x) = P(cur|x)/P(ref|x), prior-corrected
ess = lambda w: w.sum() ** 2 / (w ** 2).sum()
wc = np.minimum(w, np.quantile(w, 0.99))            # clipped: lower variance, some bias
acc_cur = (model.predict(Xcur) == ycur).mean()     # needs labels the monitor does not have
print(f"accuracy on reference             {ok_ref.mean():.3f}")
for name, wt in [("raw weights", w), ("clipped", wc)]:
    est = np.average(ok_ref, weights=wt)
    print(f"estimated on current, {name:11s} {est:.3f}   ESS {ess(wt):.0f} of {len(wt)}")
print(f"true accuracy on current          {acc_cur:.3f}")
