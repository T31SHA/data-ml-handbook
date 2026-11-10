import numpy as np
rng = np.random.default_rng(14)
U, I, k = 400, 300, 10
# implicit data: play counts driven by taste plus a long-tailed item popularity
Pt, Qt = rng.normal(size=(U, k)), rng.normal(size=(I, k))
pop = np.log(rng.pareto(1.2, I) + 1)
logit = 1.5 * (Pt @ Qt.T) / np.sqrt(k) + 0.8 * pop - 4.0
counts = rng.poisson(5 * (rng.uniform(size=(U, I)) < 1 / (1 + np.exp(-logit))))
when = rng.uniform(size=(U, I))                       # interaction timestamps
test = np.zeros((U, I), bool)                         # hold out each user's latest 20%
for u in range(U):
    seen = np.flatnonzero(counts[u])
    if len(seen) >= 5:
        test[u, seen[np.argsort(when[u, seen])[-max(1, len(seen) // 5):]]] = True
train = (counts > 0) & ~test
Ptr = train.astype(float)                             # preference p_ui

def ials(alpha, iters=10, lam=10.0, f=k):
    C = 1 + alpha * np.where(train, counts, 0)        # confidence c_ui = 1 + alpha r_ui
    X, Y = rng.normal(0, .1, (U, f)), rng.normal(0, .1, (I, f))
    for _ in range(iters):
        for A, B, Cm, Pm in ((X, Y, C, Ptr), (Y, X, C.T, Ptr.T)):
            BtB = B.T @ B                             # shared term, computed once
            for r in range(A.shape[0]):
                nz = np.flatnonzero(Pm[r]); cr = Cm[r, nz]
                M = BtB + (B[nz].T * (cr - 1)) @ B[nz] + lam * np.eye(f)
                A[r] = np.linalg.solve(M, B[nz].T @ cr)
    return X @ Y.T

def bpr(epochs=30, lr=0.05, reg=0.01, f=k):
    X, Y = rng.normal(0, .1, (U, f)), rng.normal(0, .1, (I, f))
    us, its = np.nonzero(train)
    for _ in range(epochs):
        for n in rng.permutation(len(us)):
            u, i = us[n], its[n]; j = rng.integers(I)
            if train[u, j]: continue
            d = X[u] @ (Y[i] - Y[j]); g = 1 / (1 + np.exp(d))   # sigma(-x_uij)
            xu = X[u].copy()
            X[u] += lr * (g * (Y[i] - Y[j]) - reg * X[u])
            Y[i] += lr * (g * xu - reg * Y[i]); Y[j] += lr * (-g * xu - reg * Y[j])
    return X @ Y.T

def evaluate(S, K=10):
    S = np.where(train, -np.inf, S); top = np.argsort(-S, axis=1)[:, :K]
    rec, ndcg, users = [], [], np.flatnonzero(test.any(1))
    disc = 1 / np.log2(np.arange(2, K + 2))
    for u in users:
        hit = test[u, top[u]]; n_rel = test[u].sum()
        rec.append(hit.sum() / min(K, n_rel))
        ndcg.append((hit * disc).sum() / disc[:min(K, n_rel)].sum())
    cov = len(np.unique(top[users])) / I
    return np.mean(rec), np.mean(ndcg), cov

print(f"users {U}, items {I}, train density {train.mean():.3f}, held-out pairs {test.sum()}")
models = {"popularity": np.tile(train.sum(0).astype(float), (U, 1)),
          "iALS alpha=1": ials(1.0), "iALS alpha=20": ials(20.0), "BPR": bpr()}
for name, S in models.items():
    r, n, c = evaluate(S)
    print(f"{name:13s} recall@10={r:.3f}  nDCG@10={n:.3f}  coverage={c:.2f}")
